import argparse
import base64
import concurrent.futures
import functools
import gc
import gzip
import http.client
import io
import json
import math
import socket
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from dev.tests import server_fixtures as fixtures
from server import frontend, json_codec, serve_options
from server import server as api
from server.dialects import responses as responses_dialect
from server.tool_schema import ResponsesTool


class HttpBodyBudgetTests(unittest.TestCase):
    def harness(self, **kwargs):
        runtime = kwargs.pop("runtime", fixtures.FakeRuntime())
        harness = fixtures.Harness(runtime, **kwargs)
        self.addCleanup(harness.close)
        return harness

    def wait_bytes(self, harness, amount):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if harness.server.request_bodies.stats()["active"] == amount:
                return
            time.sleep(0.005)
        self.assertEqual(harness.server.request_bodies.stats()["active"], amount)

    def wait_connections(self, harness, count, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if harness.server.connections.stats()["active"] == count:
                return
            time.sleep(0.005)
        self.assertEqual(harness.server.connections.stats()["active"], count)

    def headers(self, harness, length, path="/v1/chat/completions"):
        connection = harness.connection()
        self.addCleanup(connection.close)
        connection.putrequest("POST", path)
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(length))
        connection.endheaders()
        return connection

    def test_shared_images_stay_charged_until_the_last_pixel_read(self):
        budget = api.HttpAdmission(500)
        body = api.RequestBodyReservation(budget, 100)
        body.grow(300)
        providers = [functools.partial(bytes, n) for n in (1, 2, 3)]
        body.share_images(300, providers)
        del providers[1]
        self.assertEqual(budget.active, 400)
        body.release()
        del providers[0]
        self.assertEqual(budget.active, 300)
        providers.clear()
        self.assertEqual(budget.active, 0)

    def test_systemone_checks_expanded_body_against_server_limit(self):
        harness = self.harness(max_request_bytes=256)
        for encoding, size, expected in (
            ("gzip", 256, 200),
            ("x-gzip", 256, 200),
            ("gzip", 257, 413),
        ):
            body = {
                "state": "example",
                "questions": {"q": {"type": "choice", "criteria": {"one": None}}},
            }
            compressed = gzip.compress(json.dumps(body).encode().ljust(size))
            connection = harness.connection()
            self.addCleanup(connection.close)
            connection.request(
                "POST",
                "/v1/systemone?model=test-model",
                compressed,
                {"Content-Type": "application/json", "Content-Encoding": encoding},
            )
            response = connection.getresponse()
            self.assertEqual(response.status, expected, response.read())
            self.wait_bytes(harness, 0)
        self.assertEqual(harness.frames, [])

    def test_bad_systemone_upload_reports_detail_before_preparation(self):
        harness = self.harness()
        for encoding in ("gzip", "x-gzip", "zstd"):
            with self.subTest(encoding=encoding):
                connection = harness.connection()
                self.addCleanup(connection.close)
                connection.request(
                    "POST",
                    "/v1/systemone?model=test-model",
                    b"not compressed",
                    {"Content-Type": "application/json", "Content-Encoding": encoding},
                )
                response = connection.getresponse()
                payload = json.loads(response.read())
                self.assertEqual(response.status, 400)
                self.assertTrue(response.getheader("x-typesafe-request-id"))
                self.assertEqual(set(payload), {"detail"})
                self.assertIn(encoding.removeprefix("x-"), payload["detail"]["message"])
                self.wait_bytes(harness, 0)
        self.assertEqual(harness.frames, [])

    def test_systemone_http_errors_include_a_request_id(self):
        origin = "https://client.example"
        harness = self.harness(
            api_key="secret", max_request_bytes=64 << 20, allowed_origins=(origin,)
        )
        auth = {"Authorization": "Bearer secret"}
        ids = set()
        for status, headers in (
            (401, {}),
            (401, {"Authorization": "Bearer wrong"}),
            (413, auth | {"Content-Length": str((32 << 20) + 1)}),
            (415, auth | {"Content-Encoding": "deflate"}),
            (415, auth | {"Content-Encoding": "gzip, zstd"}),
        ):
            with self.subTest(status=status, headers=headers):
                connection = harness.connection()
                self.addCleanup(connection.close)
                connection.request(
                    "POST",
                    "/v1/systemone",
                    b"{}",
                    {"Content-Type": "application/json", "Origin": origin, **headers},
                )
                response = connection.getresponse()
                data = json.loads(response.read())
                self.assertEqual(response.status, status, data)
                self.assertEqual(response.getheader("Content-Type"), "application/json")
                self.assertTrue(data["error"]["message"])
                if status == 401:
                    self.assertEqual(response.getheader("WWW-Authenticate"), "Bearer")
                request_id = response.getheader("x-typesafe-request-id")
                self.assertTrue(request_id)
                self.assertIn(
                    "x-typesafe-request-id",
                    response.getheader("Access-Control-Expose-Headers").lower(),
                )
                self.assertNotIn(request_id, ids)
                ids.add(request_id)
                self.wait_bytes(harness, 0)
        self.assertEqual(harness.frames, [])

    def test_config_and_exact_body_boundary(self):
        for value in ("128M", "128MB", "128MiB", "134217728"):
            self.assertEqual(serve_options.parse_request_size(value), 128 * 1024**2)
        for value in ("auto", "0", "-1", "bad", str(2**64)):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                serve_options.parse_request_size(value)
        harness = self.harness(max_request_bytes=128)
        body = json.dumps({"content": "hello"}).encode().ljust(128)
        connection = self.headers(harness, len(body), "/tokenize")
        connection.send(body)
        response = connection.getresponse()
        self.assertEqual(response.status, 200, response.read())
        response.read()
        connection.close()
        self.wait_bytes(harness, 0)
        for path in (
            "/v1/chat/completions",
            "/v1/chat/completions/count_tokens",
            "/v1/messages?beta=true",
            "/v1/responses",
            "/tokenize",
            "/apply-template",
            "/v1/messages/count_tokens?beta=true",
        ):
            with self.subTest(path=path):
                response = self.headers(harness, 129, path).getresponse()
                self.assertEqual(response.status, 413)
                self.assertIn("129 bytes; limit is 128 bytes", response.read().decode())
        self.wait_bytes(harness, 0)
        status = harness.server.status()["http"]
        self.assertEqual(status["max_request_bytes"], 128)
        self.assertEqual(status["request_body_bytes"]["active"], 0)

    def test_shared_budget_rejects_before_reading_and_recovers_on_disconnect(self):
        with mock.patch.object(api, "DEFAULT_REQUEST_BODY_BUDGET", 256):
            harness = self.harness(max_request_bytes=128, queue_size=16)
        uploads = [self.headers(harness, 128) for _ in range(2)]
        self.wait_bytes(harness, 256)
        for path in (
            "/v1/chat/completions",
            "/v1/chat/completions/count_tokens",
            "/v1/messages",
            "/v1/responses",
            "/tokenize",
            "/apply-template",
            "/v1/messages/count_tokens",
        ):
            with self.subTest(path=path):
                response = self.headers(harness, 1, path).getresponse()
                self.assertEqual(response.status, 503)
                self.assertIn("request body capacity", response.read().decode())
        self.assertEqual(harness.request("GET", "/health")[0], 200)
        self.assertEqual(harness.request("GET", "/status")[0], 200)
        for upload in uploads:
            upload.close()
        self.wait_bytes(harness, 0)
        self.assertEqual(
            harness.request("POST", "/tokenize", {"content": "hello"})[0], 200
        )
        self.wait_bytes(harness, 0)

    def test_rejections_before_the_body_reach_a_client_still_uploading(self):
        # Closing with the upload unread would reset a client that still sends.
        harness = self.harness(max_request_bytes=1024, api_key="test-key")
        body = b" " * (8 * 1024 * 1024)
        authorized = {"Authorization": "Bearer test-key"}
        for path, headers, status in (
            ("/v1/chat/completions", {}, 401),
            ("/v1/chat/completions", authorized, 413),
            ("/v1/unknown", authorized, 404),
        ):
            with self.subTest(status=status):
                connection = harness.connection()
                self.addCleanup(connection.close)
                connection.request(
                    "POST",
                    path,
                    body,
                    {"Content-Type": "application/json", **headers},
                )
                response = connection.getresponse()
                self.assertEqual(response.status, status)
                response.read()

    def _refused_upload(self, harness, sent, length):
        upload = socket.create_connection(harness.server.server_address, timeout=5)
        self.addCleanup(upload.close)
        upload.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {length}\r\n\r\n".encode()
            + b" " * sent
        )
        return upload

    def test_a_refusal_reaches_a_client_that_uploads_in_chunks(self):
        size = 256 * 1024
        with mock.patch.object(api, "DEFAULT_REQUEST_BODY_BUDGET", 2 * size):
            harness = self.harness(max_request_bytes=size, queue_size=4)
        held = [self.headers(harness, size) for _ in range(2)]
        self.wait_bytes(harness, 2 * size)
        # The shared budget is full, so the server refuses this body unread.
        refused = self._refused_upload(harness, size // 2, size)
        for _ in range(8):
            refused.sendall(b" " * (size // 16))
            time.sleep(0.01)
        response = http.client.HTTPResponse(refused)
        response.begin()
        self.assertEqual(response.status, 503)
        self.assertIn("request body capacity", response.read().decode())
        # The server is done once all of the upload has arrived.
        self.wait_connections(harness, len(held), 0.5)

    def test_a_refused_upload_that_stalls_is_dropped(self):
        harness = self.harness(max_request_bytes=128, io_timeout=1)
        refused = self._refused_upload(harness, 50, 200)
        response = http.client.HTTPResponse(refused)
        response.begin()
        self.assertEqual(response.status, 413)
        self.wait_connections(harness, 1, 0.5)
        # Like any upload, it may pause for the inactivity timeout, no longer.
        self.wait_connections(harness, 0, 2)

    def test_parsed_bodies_stay_charged_while_preparation_is_pending(self):
        with mock.patch.object(api, "DEFAULT_REQUEST_BODY_BUDGET", 4096):
            harness = self.harness(max_request_bytes=1024, queue_size=8)
        body = {"messages": [{"role": "user", "content": "hello"}], "extra": "x" * 850}
        size = len(json.dumps(body).encode())
        release = threading.Event()
        prepare_lock = threading.Lock()
        prepare = harness.app.prepare

        def paused(*args, **kwargs):
            if not release.wait(3):
                raise TimeoutError("preparation test timed out")
            with prepare_lock:
                return prepare(*args, **kwargs)

        with mock.patch.object(harness.app, "prepare", side_effect=paused):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                calls = [
                    pool.submit(harness.request, "POST", "/v1/chat/completions", body)
                    for _ in range(4)
                ]
                try:
                    self.wait_bytes(harness, 4 * size)
                    self.assertEqual(
                        harness.request("POST", "/tokenize", {"content": "small"})[0],
                        200,
                    )
                    response = self.headers(harness, size).getresponse()
                    self.assertEqual(response.status, 503)
                    response.read()
                finally:
                    release.set()
                self.assertTrue(all(call.result()[0] == 200 for call in calls))
        self.wait_bytes(harness, 0)

    def test_partial_upload_timeout_parse_and_preparation_failures_release(self):
        harness = self.harness(io_timeout=0.1)
        upload = self.headers(harness, 100)
        upload.send(b"{")
        response = upload.getresponse()
        self.assertEqual(response.status, 408)
        response.read()
        self.wait_bytes(harness, 0)
        for data in (b"{", b"[]", b"\xff", b"[" * 2000):
            self.assertEqual(harness.raw_post(data, len(data))[0], 400)
            self.wait_bytes(harness, 0)
        body = {"messages": [{"role": "user", "content": "hello"}]}
        for error, status in (
            (api.APIError(400, "bad input"), 400),
            (RuntimeError("test"), 500),
        ):
            with (
                mock.patch.object(harness.app, "prepare", side_effect=error),
                mock.patch.object(api, "log_unexpected"),
            ):
                self.assertEqual(
                    harness.request("POST", "/v1/chat/completions", body)[0], status
                )
            self.wait_bytes(harness, 0)
        with mock.patch.object(
            harness.backend.runtime,
            "submit",
            side_effect=api.engine_runtime.PendingLimitExceeded("full"),
        ):
            self.assertEqual(
                harness.request("POST", "/v1/chat/completions", body)[0], 503
            )
        self.wait_bytes(harness, 0)

    def test_text_upload_releases_before_decode_finishes(self):
        plan = fixtures.Plan([[4]], block=True)
        harness = self.harness(runtime=fixtures.FakeRuntime(plan))
        body = {"messages": [{"role": "user", "content": "hello"}], "stream": True}
        connection, response = harness.open_stream("/v1/chat/completions", body)
        self.addCleanup(connection.close)
        self.addCleanup(response.close)
        self.assertTrue(plan.started.wait(1))
        self.wait_bytes(harness, 0)
        self.assertEqual(harness.server.requests.stats()["active"], 1)
        plan.release.set()
        response.read()

    def test_retained_inputs_stay_charged_until_job_is_released(self):
        admission = api.HttpAdmission(1024)
        job = SimpleJob()
        job.retained_input = [{"type": "message", "content": "x" * 200}]
        reservation = api.RequestBodyReservation(admission, 900)
        reservation.retain_for(job)
        retained_bytes = admission.active
        self.assertGreater(retained_bytes, 200)
        self.assertLess(retained_bytes, 900)
        del reservation
        self.assertEqual(admission.active, retained_bytes)
        del job
        self.assertEqual(admission.active, 0)

    def test_image_sources_stay_charged_while_held(self):
        # Until the request ends; input its API retains is charged once.
        admission = api.HttpAdmission(4096)
        job = SimpleJob()
        job.pixel_provider = functools.partial(len, "x" * 300)
        job.image_source_bytes = 300
        api.RequestBodyReservation(admission, 1000).retain_for(job)
        self.assertEqual(admission.active, 300)
        job.pixel_provider = None
        self.assertEqual(admission.active, 0)
        stored = SimpleJob()
        stored.retained_input = ["x" * 300]
        stored.pixel_provider = functools.partial(len, stored.retained_input[0])
        stored.image_source_bytes = stored.retained_image_bytes = 300
        api.RequestBodyReservation(admission, 1000).retain_for(stored)
        retained = json_codec.encoded_size([stored.retained_input])
        self.assertEqual(admission.active, retained)
        stored.pixel_provider = None
        self.assertEqual(admission.active, retained)
        del stored
        self.assertEqual(admission.active, 0)

    def test_stored_pdf_pages_need_their_own_capacity_even_from_history(self):
        runtime = fixtures.FakeRuntime()
        harness = self.harness(
            runtime=runtime, tokenizer=fixtures.ImagePadTokenizer(), max_context=65536
        )
        data = base64.b64encode(fixtures.pdf_bytes(pages=2, width=400, height=400))
        pdf = {
            "type": "input_file",
            "file_data": "data:application/pdf;base64," + data.decode(),
        }
        history = [{"role": "user", "content": [pdf]}]
        harness.app.response_store.put({"id": "resp_previous"}, history)
        for body in (
            {"input": history},
            {"input": history, "store": False},
            {"input": "continue", "previous_response_id": "resp_previous"},
        ):
            with self.subTest(
                history="previous_response_id" in body, store=body.get("store")
            ):
                runtime.requests.clear()
                harness.server.request_bodies = api.HttpAdmission(4096)
                payload = harness.post("/v1/responses", body, status=503)
                self.assertEqual(payload["error"]["code"], "frontend_overloaded")
                self.assertFalse(runtime.requests)
                self.wait_bytes(harness, 0)

    def test_a_stored_image_and_pdf_share_only_the_original_image(self):
        app = self.harness(
            tokenizer=fixtures.ImagePadTokenizer(), max_context=65536
        ).app
        url = fixtures.png_data_url()
        pdf = base64.b64encode(fixtures.pdf_bytes(pages=2)).decode()
        content = [
            {"type": "input_image", "image_url": {"url": url}},
            {"type": "input_file", "file_data": "data:application/pdf;base64," + pdf},
        ]
        for provider_first in (True, False):
            with self.subTest(provider_first=provider_first):
                admission = api.HttpAdmission(1 << 20)
                reservation = api.RequestBodyReservation(admission, 4096)
                job, conversation = responses_dialect.prepare(
                    app,
                    {"input": [{"role": "user", "content": content}]},
                    reserve_input=reservation.grow,
                    deadline=fixtures.FOREVER,
                )
                reservation.retain_for(job)
                sources = job.image_source_bytes
                retained = json_codec.encoded_size([job.retained_input])
                self.assertGreater(sources, len(url))
                self.assertEqual(admission.active, retained + sources - len(url))
                if provider_first:
                    job.pixel_provider = None
                    self.assertEqual(admission.active, retained)
                    del job, conversation
                else:
                    provider = job.pixel_provider
                    del job, conversation
                    self.assertEqual(admission.active, sources)
                    del provider
                self.assertEqual(admission.active, 0)

    def test_responses_input_is_charged_through_stream_and_cancel(self):
        plan = fixtures.Plan([[4]], block=True)
        harness = self.harness(runtime=fixtures.FakeRuntime(plan))
        body = {
            "input": "retained history " * 1000,
            "stream": True,
            "reasoning": {"effort": "none"},
        }
        enabled = gc.isenabled()
        gc.disable()
        try:
            connection, response = harness.open_stream("/v1/responses", body)
            self.addCleanup(connection.close)
            self.addCleanup(response.close)
            self.assertTrue(plan.started.wait(1))
            self.assertGreater(harness.server.request_bodies.stats()["active"], 16000)
            response.close()
            connection.close()
            self.assertTrue(plan.ended.wait(1))
            for thread in harness.backend.runtime.threads:
                thread.join(1)
            # This fixture archives callbacks, which the transport drops.
            self.assertGreater(harness.server.request_bodies.stats()["active"], 0)
            harness.backend.runtime.calls.clear()
            self.wait_bytes(harness, 0)
        finally:
            if enabled:
                gc.enable()

    def test_a_failed_request_is_freed_without_a_collection(self):
        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)
        for stream in (False, True):
            with self.subTest(stream=stream):
                plan = fixtures.Plan([[4]], block=True)
                harness = self.harness(runtime=fixtures.FakeRuntime(plan))
                harness.request(
                    "POST",
                    "/v1/responses",
                    {
                        "input": "retained history " * 1000,
                        "stream": stream,
                        "timeout": 0.2,
                        "reasoning": {"effort": "none"},
                    },
                )
                self.assertTrue(plan.ended.wait(1))
                for thread in harness.backend.runtime.threads:
                    thread.join(1)
                harness.backend.runtime.calls.clear()
                self.wait_bytes(harness, 0)

    def test_tool_and_response_schemas_remain_charged(self):
        admission = api.HttpAdmission(4096)
        job = SimpleJob()
        schema = {"type": "string", "description": "x" * 300}
        job.tool_policy = SimpleNamespace(
            schemas={"tool": schema},
            responses_tools={"tool": ResponsesTool("ns", "tool", "function")},
        )
        job.response_format = {"type": "json_schema", "json_schema": {"schema": schema}}
        reservation = api.RequestBodyReservation(admission, 2048)
        reservation.retain_for(job)
        self.assertGreater(admission.active, 600)
        self.assertLess(admission.active, 2048)
        del job
        self.assertEqual(admission.active, 0)

    def test_expanded_history_needs_additional_capacity(self):
        admission = api.HttpAdmission(256)
        job = SimpleJob()
        job.retained_input = ["x" * 200]
        reservation = api.RequestBodyReservation(admission, 10)
        reservation.retain_for(job)
        self.assertGreater(admission.active, 200)
        blocked = api.RequestBodyReservation(admission, 1)
        other = SimpleJob()
        other.retained_input = ["x" * 200]
        with self.assertRaises(api.APIError) as error:
            blocked.retain_for(other)
        self.assertEqual(error.exception.status, 503)
        blocked.release()
        del job
        self.assertEqual(admission.active, 0)

    def test_history_admission_precedes_decode_and_recovers(self):
        harness = self.harness()
        harness.server.request_bodies = api.HttpAdmission(1024)
        history = [{"role": "user", "content": "x" * 2048}]
        harness.app.response_store.put({"id": "resp_previous"}, history)
        record = harness.app.response_store.get("resp_previous")
        body = {"input": "continue", "previous_response_id": "resp_previous"}
        with mock.patch.object(frontend.json, "loads", wraps=json.loads) as decode:
            harness.post("/v1/responses", body, status=503)
            self.assertFalse(
                any(
                    call.args[0] is record.history_json
                    for call in decode.call_args_list
                )
            )
        self.assertFalse(harness.backend.runtime.requests)
        self.wait_bytes(harness, 0)
        harness.server.request_bodies = api.HttpAdmission(4096)
        harness.post("/v1/responses", body)
        self.assertIn("x" * 2048, str(harness.tokenizer.templates))
        harness.backend.runtime.calls.clear()
        self.wait_bytes(harness, 0)

    def test_history_reservation_releases_after_preparation_error(self):
        harness = self.harness()
        harness.app.response_store.put(
            {"id": "resp_previous"}, [{"role": "user", "content": "old history"}]
        )
        body = {"input": "continue", "previous_response_id": "resp_previous"}
        with mock.patch.object(
            harness.app, "chat_job", side_effect=api.APIError(400, "invalid input")
        ):
            self.assertEqual(harness.request("POST", "/v1/responses", body)[0], 400)
        self.wait_bytes(harness, 0)
        self.assertEqual(harness.app.preparation_active, 0)

    def test_upload_deadline_scales_with_body_size_and_caps_at_request_deadline(self):
        for length, request_seconds, expected in (
            (1024, 1800, 30 + 1 / 512),
            (128 * 1024**2, 1800, 286),
            (256 * 1024**2, 1800, 542),
            (256 * 1024**2, math.inf, 542),
            (128 * 1024**2, 5, 5),
        ):
            with self.subTest(length=length, request_seconds=request_seconds):
                now = 0.0
                socket_timeout = 30.0

                def settimeout(value):
                    nonlocal socket_timeout
                    socket_timeout = value

                def drip(size):
                    nonlocal now
                    now += min(10, socket_timeout)
                    if socket_timeout < 10:
                        raise TimeoutError
                    return b" "

                handler = object.__new__(api.FrontendHandler)
                handler.headers = http.client.HTTPMessage()
                handler.headers["Content-Type"] = "application/json"
                handler.headers["Content-Length"] = str(length)
                handler.server = SimpleNamespace(
                    max_request_bytes=length,
                    request_bodies=api.HttpAdmission(length),
                )
                handler.connection = SimpleNamespace(settimeout=settimeout)
                handler.rfile = SimpleNamespace(read1=drip)
                try:
                    with (
                        mock.patch.object(
                            api.time, "monotonic", side_effect=lambda: now
                        ),
                        self.assertRaises(TimeoutError),
                    ):
                        handler._read_json_body(request_seconds)
                    self.assertAlmostEqual(now, expected)
                finally:
                    handler._body_reservation.release()
                self.assertEqual(handler.server.request_bodies.active, 0)

    @mock.patch.object(api, "HTTP_UPLOAD_BYTES_PER_SECOND", 20)
    def test_active_upload_can_outlast_idle_timeout(self):
        harness = self.harness(io_timeout=2)
        payload = json.dumps({"content": "hello"}).encode().ljust(100)
        connection = self.headers(harness, len(payload), "/tokenize")
        for offset in range(0, len(payload), 10):
            connection.send(payload[offset : offset + 10])
            time.sleep(0.25)
        response = connection.getresponse()
        self.assertEqual(response.status, 200, response.read())
        response.read()
        self.wait_bytes(harness, 0)

    @mock.patch.object(api, "HTTP_UPLOAD_BYTES_PER_SECOND", 256)
    def test_drip_uploads_expire_and_restore_shared_capacity(self):
        with mock.patch.object(api, "DEFAULT_REQUEST_BODY_BUDGET", 256):
            harness = self.harness(max_request_bytes=128, io_timeout=0.4)
        uploads = [self.headers(harness, 128, "/tokenize") for _ in range(2)]
        self.wait_bytes(harness, 256)
        response = self.headers(harness, 1, "/tokenize").getresponse()
        self.assertEqual(response.status, 503, response.read())
        response.read()
        for _ in range(14):
            for connection in uploads:
                try:
                    connection.send(b" ")
                except OSError:
                    pass
            time.sleep(0.08)
        for connection in uploads:
            response = connection.getresponse()
            self.assertEqual(response.status, 408, response.read())
            response.read()
        self.wait_bytes(harness, 0)
        self.assertEqual(harness.request("GET", "/health")[0], 200)
        self.assertEqual(
            harness.request("POST", "/tokenize", {"content": "hello"})[0], 200
        )
        self.wait_bytes(harness, 0)

    def test_active_upload_still_obeys_request_deadline(self):
        harness = self.harness(io_timeout=1, timeout=0.3)
        connection = self.headers(harness, 100, "/tokenize")
        for _ in range(5):
            try:
                connection.send(b" ")
            except (BrokenPipeError, ConnectionResetError):
                break
            time.sleep(0.05)
        response = connection.getresponse()
        self.assertEqual(response.status, 408, response.read())
        response.read()
        self.wait_bytes(harness, 0)

    def test_parallel_reservations_do_not_overcommit(self):
        admission = api.HttpAdmission(1000)
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            admitted = list(pool.map(lambda _: admission.acquire(100), range(100)))
        self.assertEqual(sum(admitted), 10)
        self.assertEqual(admission.active, 1000)
        for _ in range(10):
            admission.release(100)
        self.assertEqual(admission.active, 0)

    def test_large_multimodal_body_reaches_image_preparation_and_native_submission(
        self,
    ):
        harness = self.harness(
            tokenizer=fixtures.ImagePadTokenizer(),
            max_context=32768,
            timeout=30,
        )
        images = []
        for index in range(5):
            payload = io.BytesIO()
            Image.new("RGB", (1024, 1024), (index, 30, 90)).save(
                payload, format="PNG", compress_level=0
            )
            images.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,"
                        + base64.b64encode(payload.getvalue()).decode()
                    },
                }
            )
        body = {"messages": [{"role": "user", "content": images}], "max_tokens": 8}
        self.assertGreater(len(json.dumps(body)), 16 * 1024**2)
        harness.post("/v1/chat/completions", body)
        request = harness.backend.runtime.requests[-1]
        self.assertEqual(len(request.frame.image_spans), 5)
        self.assertEqual(
            len(request.pixel_provider(4)), request.frame.image_spans[4].pixel_bytes
        )
        del request
        # This fixture archives its calls, which hold the sources.
        self.assertGreater(
            harness.server.request_bodies.stats()["active"], 16 * 1024**2
        )
        harness.backend.runtime.requests.clear()
        harness.backend.runtime.calls.clear()
        self.wait_bytes(harness, 0)


class SimpleJob:
    tool_policy = None
    retained_input = None
    response_format = None
    stop_sequences = ()
    pixel_provider = None
    image_source_bytes = 0
    retained_image_bytes = 0
