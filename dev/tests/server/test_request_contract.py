import array
import base64
import dataclasses
import errno
import http.client
import json
import select
import socket
import struct
import sys
import unittest
from functools import partial
from unittest import mock

from dev.tests import native_peer
from dev.tests.server_fixtures import (
    FOREVER,
    FakeConstraintFactory,
    FakeFactory,
    FakeRuntime,
    Harness,
    HarnessTestCase,
    TemplateTokenizer,
    chat_body,
    empty_page_cache,
    make_frontend,
    no_signed_thinking,
    pdf_bytes,
    request,
    reserve_unbounded,
    responses_body,
)
from server import (
    documents,
    json_codec,
    runtime,
    schema_validation,
    supervision,
    tool_schema,
)
from server import frontend as request_frontend
from server import protocol as wire
from server import server as api
from server.chat_messages import normalize_messages
from server.dialects import anthropic as anthropic_dialect
from server.dialects import responses as responses_dialect
from server.errors import APIError


class RequestContractTests(HarnessTestCase):
    def test_a_null_field_is_one_left_out(self):
        # As clients mean it that write every field they do not set.
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)
        messages = [{"role": "user", "content": "Hi"}]
        for path, body in (
            (
                "/v1/chat/completions",
                {
                    "messages": [
                        {"role": "system", "content": "Be brief.", "tools": None},
                        *messages,
                    ],
                    "max_tokens": 16,
                    "stream_options": {"include_usage": None},
                    **dict.fromkeys(
                        (
                            "model",
                            "stream",
                            "temperature",
                            "top_p",
                            "n",
                            "seed",
                            "stop",
                            "priority",
                            "ignore_eos",
                            "return_progress",
                            "tools",
                            "tool_choice",
                            "parallel_tool_calls",
                            "response_format",
                            "chat_template_kwargs",
                            "cache_salt",
                        )
                    ),
                },
            ),
            (
                "/v1/completions",
                {
                    "prompt": "Hi",
                    **dict.fromkeys(
                        ("model", "n", "best_of", "max_tokens", "echo", "logprobs")
                    ),
                },
            ),
            (
                "/v1/chat/completions",
                {
                    "messages": messages,
                    "response_format": {"type": "text", "json_schema": None},
                },
            ),
            (
                "/v1/responses",
                {
                    "input": "Hi",
                    **dict.fromkeys(
                        ("model", "instructions", "tools", "reasoning", "truncation")
                    ),
                },
            ),
            (
                # openai-python's EasyInputMessage and CustomTool as
                # model_dump() writes them.
                "/v1/responses",
                {
                    "input": [
                        {"content": "Hi", "role": "user", "phase": None, "type": None}
                    ],
                    "tools": [
                        {
                            "name": "apply_patch",
                            "type": "custom",
                            **dict.fromkeys(
                                (
                                    "allowed_callers",
                                    "defer_loading",
                                    "description",
                                    "format",
                                )
                            ),
                        }
                    ],
                },
            ),
            (
                "/v1/messages",
                {
                    "model": "test-model",
                    "max_tokens": 16,
                    "messages": [
                        *messages,
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "", "signature": None},
                                {
                                    "type": "tool_use",
                                    "id": "t",
                                    "name": "f",
                                    "input": {},
                                },
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "t",
                                    "content": None,
                                    "is_error": None,
                                }
                            ],
                        },
                    ],
                    "tools": [{"name": "f", "type": None, "input_schema": None}],
                    "tool_choice": {"type": "auto", "disable_parallel_tool_use": None},
                    "output_config": {"effort": None, "format": None},
                    **dict.fromkeys(("stream", "system", "thinking", "metadata")),
                },
            ),
        ):
            with self.subTest(path=path):
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, 200, payload)

    def test_a_request_timeout_is_capped_at_the_server_timeout(self):
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)
        deadline = harness.app.request_deadline({"timeout": 1e6}, 10)
        self.assertEqual(deadline, 10 + harness.app.request_timeout)

    def test_invalid_generation_fields_fail_before_document_rendering(self):
        constraints = FakeConstraintFactory()
        harness = Harness(FakeRuntime(), constraint_factory=constraints)
        self.addCleanup(harness.close)
        pdf = base64.b64encode(pdf_bytes(pages=1)).decode()
        document = {
            "type": "file",
            "file": {"file_data": "data:application/pdf;base64," + pdf},
        }
        tool = {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
        }
        rendering = "the PDF reached rendering"
        invalid = (
            ({"temperature": 5}, "temperature must be"),
            ({"seed": -(2**63) - 1}, "seed must be"),
            ({"priority": "urgent"}, "priority must be"),
            ({"n": 2}, "n, logprobs and top_logprobs"),
            ({"top_logprobs": 3}, "n, logprobs and top_logprobs"),
            ({"continue_final_message": True}, "continue_final_message is not"),
        )
        # The valid request shows that the PDF otherwise reaches the renderer.
        for fields, message in (*invalid, ({}, rendering)):
            with (
                self.subTest(fields=fields),
                empty_page_cache(),
                mock.patch.object(
                    documents, "_render", side_effect=APIError(400, rendering)
                ) as render,
            ):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "test-model",
                        "messages": [{"role": "user", "content": [document]}],
                        **fields,
                    },
                )
                self.assertEqual(status, 400, payload)
                self.assertIn(message, json.loads(payload)["error"]["message"])
                self.assertEqual(render.called, not fields)
        for fields, message in invalid:
            with self.subTest(fields=fields, tools=True):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "Look it up."}],
                        "tools": [tool],
                        **fields,
                    },
                )
                self.assertEqual(status, 400, payload)
                self.assertIn(message, json.loads(payload)["error"]["message"])
                self.assertEqual(constraints.grammars, [])

    def test_enabled_thinking_honors_effort(self):
        for effort in ("low", "medium", "high", "xhigh", "max"):
            converted = anthropic_dialect.to_chat_prompt(
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": 4096,
                    "thinking": {"type": "enabled", "budget_tokens": 1024},
                    "output_config": {"effort": effort},
                },
                thinking_resolver=no_signed_thinking,
            )
            self.assertEqual(converted["reasoning_effort"], effort)

    def test_tool_call_id_survives_normalization(self):
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_42",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"value":1}'},
                    }
                ],
            }
        ]
        self.assertEqual(
            normalize_messages(
                [{"role": "user", "content": "Hi"}, *messages],
                vision=True,
            )[1]["tool_calls"][0]["id"],
            "call_42",
        )

    def test_a_message_of_an_unknown_role_is_refused_not_dropped(self):
        for role in ("usr", "assistan", "USER", None):
            with self.subTest(role=role):
                with self.assertRaisesRegex(APIError, "unsupported message role"):
                    normalize_messages(
                        [
                            {"role": "user", "content": "Hi"},
                            {"role": role, "content": "lost?"},
                        ],
                        vision=True,
                    )

    def test_history_reads_reasoning_and_text_parts_as_clients_send_them(self):
        image = "data:image/png;base64,AAAA"
        normalized = normalize_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "output_text", "text": "look"},
                        {"type": "input_image", "image_url": image},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "I can't "},
                        {"type": "refusal", "refusal": "do that."},
                    ],
                    "reasoning": "thought",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning": "other",
                    "reasoning_content": "own",
                },
                # Reasoning that is not text, which some clients send, is left out.
                {"role": "assistant", "content": "", "reasoning": {"effort": "low"}},
                {"role": "user", "content": "why?"},
            ],
            vision=True,
        )
        self.assertEqual(
            normalized[0]["content"],
            [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": image}},
            ],
        )
        self.assertEqual(
            [
                (message["content"], message["reasoning_content"])
                for message in normalized[1:3]
            ],
            [("I can't do that.", "thought"), ("", "own")],
        )
        self.assertNotIn("reasoning_content", normalized[3])
        # A part of an unknown kind is refused, whatever JSON names it.
        for role in ("user", "assistant"):
            for kind in ([], {}, None, "audio"):
                with (
                    self.subTest(role=role, kind=kind),
                    self.assertRaises(APIError) as caught,
                ):
                    normalize_messages(
                        [
                            {"role": "user", "content": "Hi"},
                            {"role": role, "content": [{"type": kind, "text": "x"}]},
                        ],
                        vision=True,
                    )
                self.assertEqual(caught.exception.status, 400)

    def test_a_template_refusal_reaches_the_client(self):
        tokenizer = TemplateTokenizer(
            "{% for message in messages %}"
            "{% if message.content == 'refused' %}"
            "{{ raise_exception('This template refuses it.') }}"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        )
        app = make_frontend(tokenizer, None, "test-model", 128, 1, 2, vision=True)
        with self.assertRaises(APIError) as caught:
            app.prepare(
                chat_body(messages=[{"role": "user", "content": "refused"}]),
                deadline=FOREVER,
            )
        self.assertEqual(
            (caught.exception.status, caught.exception.message),
            (400, "messages could not be rendered: This template refuses it."),
        )

    def test_trailing_bytes_do_not_hide_connection_close(self):
        local, peer = socket.socketpair()
        self.addCleanup(local.close)
        self.addCleanup(peer.close)
        handler = object.__new__(api.FrontendHandler)
        handler.connection = local
        self.assertFalse(handler.client_disconnected())
        peer.sendall(b"trailing")
        peer.close()
        self.assertFalse(handler.client_disconnected())
        self.assertTrue(handler.client_disconnected())

    def test_descriptor_exhaustion_does_not_read_as_a_disconnect(self):
        local, peer = socket.socketpair()
        self.addCleanup(local.close)
        self.addCleanup(peer.close)
        handler = object.__new__(api.FrontendHandler)
        handler.connection = local
        exhausted = OSError(errno.EMFILE, "Too many open files")
        with mock.patch("select.kqueue", side_effect=exhausted):
            self.assertFalse(handler.client_disconnected())

    def test_reset_client_reads_as_disconnected(self):
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)
        client = socket.create_connection(listener.getsockname())
        accepted, _ = listener.accept()
        self.addCleanup(accepted.close)
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        client.close()
        self.assertTrue(select.select([accepted], [], [], 2)[0])
        handler = object.__new__(api.FrontendHandler)
        handler.connection = accepted
        self.assertTrue(handler.client_disconnected())

    def test_a_client_out_of_reach_reads_as_disconnected(self):
        # As a laptop that left the network during its answer.
        local, peer = socket.socketpair()
        self.addCleanup(local.close)
        self.addCleanup(peer.close)
        peer.sendall(b"x")
        handler = object.__new__(api.FrontendHandler)
        handler.connection = mock.Mock(fileno=local.fileno)
        handler.connection.recv.side_effect = OSError(errno.EHOSTDOWN, "Host is down")
        self.assertTrue(handler.client_disconnected())

    def test_a_write_to_a_client_out_of_reach_is_no_fault_of_the_server(self):
        class OutOfReach(socket.socket):
            def sendall(self, *_):
                raise OSError(errno.EHOSTDOWN, "Host is down")

        local, peer = socket.socketpair()
        self.addCleanup(peer.close)
        connection = OutOfReach(fileno=local.detach())
        self.addCleanup(connection.close)
        handler = self.stream_handler(connection)
        handler.server = mock.Mock()
        handler.response_started = True
        job, send_error = mock.Mock(), mock.Mock()
        with mock.patch.object(api, "log_unexpected") as log:
            handler.guarded_stream(job, lambda: handler.sse({"n": 1}), send_error)
        handler.app.backend.cancel.assert_called_once_with(job)
        log.assert_not_called()
        send_error.assert_not_called()

    def test_connections_probe_a_silent_client(self):
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)
        client = socket.create_connection(listener.getsockname())
        self.addCleanup(client.close)
        accepted, _ = listener.accept()
        self.addCleanup(accepted.close)
        handler = object.__new__(api.FrontendHandler)
        handler.request = accepted
        handler.setup()
        self.addCleanup(handler.rfile.close)
        self.addCleanup(handler.wfile.close)
        self.assertTrue(accepted.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE))
        # A client that stops answering is dropped 60 s after its last data.
        option = partial(accepted.getsockopt, socket.IPPROTO_TCP)
        self.assertEqual(
            option(socket.TCP_KEEPALIVE)
            + option(socket.TCP_KEEPINTVL) * option(socket.TCP_KEEPCNT),
            60,
        )

    def stream_handler(self, connection):
        handler = object.__new__(api.FrontendHandler)
        handler.request = connection
        handler.client_address = ("127.0.0.1", 0)
        handler.request_version = handler.protocol_version
        handler.requestline = "POST /v1/chat/completions HTTP/1.1"
        handler.command = "POST"
        handler.setup()
        self.addCleanup(handler.rfile.close)
        self.addCleanup(handler.wfile.close)
        return handler

    def test_a_stream_sends_each_event_as_it_is_written(self):
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)
        client = socket.create_connection(listener.getsockname())
        self.addCleanup(client.close)
        accepted, _ = listener.accept()
        self.addCleanup(accepted.close)
        handler = self.stream_handler(accepted)
        nagle_off = partial(accepted.getsockopt, socket.IPPROTO_TCP, socket.TCP_NODELAY)
        # A response written whole leaves at once as its connection closes.
        self.assertFalse(nagle_off())
        # A stream's events are written apart, as the engine produces them:
        # none waits for the client to acknowledge the one before.
        handler.start_event_stream()
        handler.sse({"n": 1})
        self.assertTrue(nagle_off())
        client.settimeout(2)
        received = b""
        while not received.endswith(b'data: {"n":1}\n\n'):
            received += client.recv(4096)
        self.assertTrue(received.startswith(b"HTTP/1.1 200 OK\r\n"))

    def test_a_stream_on_a_unix_socket_takes_no_tcp_options(self):
        local, peer = socket.socketpair()
        self.addCleanup(local.close)
        self.addCleanup(peer.close)
        handler = self.stream_handler(local)
        handler.start_event_stream()
        peer.settimeout(2)
        self.assertTrue(peer.recv(4096).startswith(b"HTTP/1.1 200 OK\r\n"))

    def test_a_client_reset_before_it_is_served_ends_as_a_reset(self):
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)
        client = socket.create_connection(listener.getsockname())
        accepted, _ = listener.accept()
        self.addCleanup(accepted.close)
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        client.close()
        self.assertTrue(select.select([accepted], [], [], 2)[0])
        handler = object.__new__(api.FrontendHandler)
        handler.request = accepted
        # The server ends a reset connection without logging it.
        with self.assertRaises(ConnectionResetError):
            handler.setup()

    def test_a_socket_option_refused_for_another_reason_is_reported(self):
        handler = object.__new__(api.FrontendHandler)
        refused = OSError(errno.ENOPROTOOPT, "Protocol not available")
        handler.request = mock.Mock(setsockopt=mock.Mock(side_effect=refused))
        # Only a client's reset ends a connection quietly.
        with self.assertRaises(OSError) as raised:
            handler.setup()
        self.assertNotIsInstance(raised.exception, ConnectionResetError)
        self.assertEqual(raised.exception.errno, errno.ENOPROTOOPT)

    def test_a_client_keepalive_found_gone_reads_as_disconnected(self):
        local, peer = socket.socketpair()
        self.addCleanup(local.close)
        self.addCleanup(peer.close)
        peer.sendall(b"x")

        class TimedOut:
            def fileno(self):
                return local.fileno()

            def recv(self, *_):
                raise TimeoutError(errno.ETIMEDOUT, "Operation timed out")

        handler = object.__new__(api.FrontendHandler)
        handler.connection = TimedOut()
        self.assertTrue(handler.client_disconnected())

    def test_unsupported_http_version_is_rejected_before_header_validation(self):
        handler = object.__new__(api.FrontendHandler)
        handler.server = mock.Mock()
        handler.connection = mock.Mock()
        handler.request_version = "HTTP/0.9"
        handler.headers = {}
        handler.send_error = mock.Mock()
        with mock.patch.object(
            api.BaseHTTPRequestHandler, "parse_request", return_value=True
        ):
            self.assertFalse(handler.parse_request())
        handler.send_error.assert_called_once_with(505, "HTTP version not supported")
        self.assertTrue(handler.close_connection)

    def test_unparsable_requests_get_an_http_1_1_json_error(self):
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)
        # Each request is all the server reads: bytes it left unread would
        # reset the connection under its response.
        for data, status, code in (
            (b"GARBAGE\r\n", 400, "invalid_request_error"),
            (b"GET / FOO/1.1\r\n", 400, "invalid_request_error"),
            # HTTP/0.9's request line, which has no version. Python before
            # 3.13 reads headers after it all the same.
            (
                b"GET /\r\n" + b"\r\n" * (sys.version_info < (3, 13)),
                505,
                "http_version_not_supported",
            ),
            # One byte over the stdlib's request and header line limits.
            (b"x" * 65537, 414, "invalid_request_error"),
            # Anthropic's errors carry no code.
            (b"POST /v1/messages HTTP/1.1\r\n" + b"x" * 65537, 431, None),
        ):
            with self.subTest(data=data[:24]):
                client = socket.create_connection(
                    harness.server.server_address, timeout=2
                )
                self.addCleanup(client.close)
                client.sendall(data)
                response = http.client.HTTPResponse(client)
                response.begin()
                self.assertEqual((response.version, response.status), (11, status))
                self.assertEqual(response.getheader("Connection"), "close")
                self.assertEqual(response.getheader("Content-Type"), "application/json")
                payload = json.loads(response.read())
                self.assertEqual(payload.get("type"), None if code else "error")
                self.assertEqual(payload["error"].get("code"), code)
                self.assertTrue(payload["error"]["message"])

    def test_every_error_on_a_path_answers_as_its_api(self):
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)
        openai_404 = {
            "error": {
                "message": "not found",
                "type": "invalid_request_error",
                "code": "not_found",
            }
        }
        anthropic_404 = {
            "type": "error",
            "error": {"type": "not_found_error", "message": "not found"},
        }
        for method, path, status, payload in (
            # A method the server does not implement is a server error.
            (
                "PUT",
                "/v1/chat/completions",
                501,
                {
                    "error": {
                        "message": "Unsupported method ('PUT')",
                        "type": "server_error",
                        "code": "not_implemented",
                    }
                },
            ),
            (
                "PUT",
                "/v1/messages",
                501,
                {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": "Unsupported method ('PUT')",
                    },
                },
            ),
            # Anthropic's paths answer as its API does whatever the method,
            # its unknown paths too.
            ("GET", "/v1/messages", 404, anthropic_404),
            ("DELETE", "/v1/messages/count_tokens", 404, anthropic_404),
            ("POST", "/v1/messages/batches", 404, anthropic_404),
            # A path that only begins as theirs is not one of them.
            ("POST", "/v1/messagesX", 404, openai_404),
            ("GET", "/v1/messages_batches", 404, openai_404),
            ("GET", "/v1/systemone", 404, openai_404),
            ("POST", "/v1/unknown", 404, openai_404),
        ):
            with self.subTest(method=method, path=path):
                response = harness.request(
                    method, path, {} if method == "POST" else None
                )
                self.assertEqual(
                    (response[0], json.loads(response[2])), (status, payload)
                )

    def test_only_a_retryable_refusal_invites_a_retry(self):
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)

        def retry_after(path):
            connection = harness.connection()
            self.addCleanup(connection.close)
            connection.request("GET", path)
            response = connection.getresponse()
            response.read()
            return response.status, response.getheader("Retry-After")

        self.assertEqual(retry_after("/ready"), (200, None))
        self.assertEqual(retry_after("/v1/unknown"), (404, None))
        with mock.patch.object(harness.backend, "is_ready", return_value=False):
            self.assertEqual(retry_after("/ready"), (503, "1"))

    def test_missing_native_executable_has_upgrade_guidance(self):
        with self.assertRaisesRegex(
            runtime.EngineUnhealthy, "Start Splash again from the current installation"
        ):
            runtime.MultiplexedRuntime(
                process_factory=mock.Mock(side_effect=FileNotFoundError()),
                eager_start=True,
            )

    def test_head_and_options(self):
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)
        status, headers, payload = harness.request("HEAD", "/health")
        self.assertEqual((status, payload), (200, b""))
        self.assertNotIn("Python", str(headers))
        self.assertEqual(harness.request("OPTIONS", "/v1/messages")[0], 204)

    def test_stream_failure_before_admission_preserves_retryable_http_status(self):
        class DelayedHandler(api.FrontendHandler):
            def setup(self):
                super().setup()
                self._last_sse_write = 0.0

        class RejectBeforeStart(FakeRuntime):
            def _run(self, call):
                call.complete(
                    error=api.APIError(503, "retry later", "resource_timeout")
                )

        harness = Harness(RejectBeforeStart())
        harness.server.RequestHandlerClass = DelayedHandler
        self.addCleanup(harness.close)
        for path in (
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
        ):
            body = {"model": "test-model", "stream": True, "max_tokens": 16}
            if path == "/v1/responses":
                body["input"] = "hello"
            elif path == "/v1/completions":
                body["prompt"] = "hello"
            else:
                body["messages"] = [{"role": "user", "content": "hello"}]
            with self.subTest(path=path):
                status, headers, payload = harness.request("POST", path, body)
                self.assertEqual(status, 503, payload)
                self.assertIn("application/json", headers)

    def test_template_diagnostic_points_to_template_without_logging_content(self):
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)

        def helper():
            raise ValueError("private message contents")

        namespace = {"helper": helper}
        exec(
            compile("def render(*args):\n    helper()\n", "<template>", "exec"),
            namespace,
        )
        with (
            mock.patch.object(
                harness.app, "_apply_chat_template", side_effect=namespace["render"]
            ),
            mock.patch.object(request_frontend, "print_status") as log,
        ):
            with self.assertRaises(api.APIError):
                harness.app.prepare(
                    {
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hello"}],
                    },
                    deadline=FOREVER,
                )
        self.assertEqual(
            log.call_args.args[0], "Template error · ValueError · <template>:2"
        )

    def test_schema_validation_is_bounded_and_preserves_patterns(self):
        schema = {
            "type": "object",
            "patternProperties": {"^key": {"type": "integer"}},
            "additionalProperties": False,
        }
        validator = schema_validation.build_validator(schema)
        self.assertTrue(validator.is_valid({"key_one": 1}))
        self.assertFalse(validator.is_valid({"other": 1}))
        self.assertFalse(validator.is_valid({"key_one": "1"}))
        # Exercise the timeout path without an adversarial pattern or workload.
        with mock.patch.object(
            schema_validation.regex, "search", side_effect=TimeoutError
        ):
            with self.assertRaises(schema_validation.SchemaEvaluationError):
                validator.is_valid({"key_one": 1})

    def test_build_validator_reuses_a_cached_instance_for_the_same_schema(self):
        schema_a = {"type": "object", "properties": {"x": {"type": "integer"}}}
        schema_b = {"type": "object", "properties": {"x": {"type": "string"}}}
        first = schema_validation.build_validator(schema_a)
        second = schema_validation.build_validator(dict(schema_a))
        third = schema_validation.build_validator(schema_b)
        self.assertIs(first, second)
        self.assertIsNot(first, third)

    def test_nonstring_schema_is_a_request_error(self):
        for value in ([], {}, 1):
            schema = {"type": "object", "$schema": value}
            for normalize in (
                partial(
                    tool_schema.normalize_tools,
                    [
                        {
                            "type": "function",
                            "function": {
                                "name": "test",
                                "parameters": schema,
                                "strict": True,
                            },
                        }
                    ],
                    "auto",
                    True,
                ),
                partial(
                    tool_schema.normalize_response_format,
                    {"type": "json_schema", "json_schema": {"schema": schema}},
                ),
            ):
                with (
                    self.subTest(value=value),
                    self.assertRaises(api.APIError) as caught,
                ):
                    normalize()
                self.assertEqual(caught.exception.status, 400)

    def test_schemas_nest_no_deeper_than_they_are_read(self):
        def nested(depth):
            schema = {"type": "string"}
            for _ in range(depth - 1):
                schema = {"type": "array", "items": schema}
            return schema

        for normalize, invalid in (
            (
                lambda schema: tool_schema.normalize_tools(
                    [
                        {
                            "type": "function",
                            "function": {
                                "name": "test",
                                "parameters": schema,
                                "strict": True,
                            },
                        }
                    ],
                    "auto",
                    True,
                ),
                "invalid tool schema for test",
            ),
            (
                lambda schema: tool_schema.normalize_response_format(
                    {"type": "json_schema", "json_schema": {"schema": schema}}
                ),
                "invalid response schema",
            ),
        ):
            with self.subTest(invalid=invalid):
                normalize(nested(tool_schema.MAX_SCHEMA_DEPTH))
                with self.assertRaises(api.APIError) as caught:
                    normalize(nested(tool_schema.MAX_SCHEMA_DEPTH + 1))
                self.assertEqual(
                    (caught.exception.status, caught.exception.message),
                    (
                        400,
                        f"{invalid}: nested more than "
                        f"{tool_schema.MAX_SCHEMA_DEPTH} levels deep",
                    ),
                )
        # The deepest schema a body can carry, three levels inside it, is
        # refused as a schema, not as unreadable JSON.
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"schema": nested(json_codec.MAX_DEPTH - 3)},
                },
            },
        )
        self.assertEqual(status, 400, payload)
        self.assertEqual(
            json.loads(payload)["error"]["message"],
            "invalid response schema: nested more than 64 levels deep",
        )
        self.assertEqual(harness.backend.runtime.requests, [])

    def test_json_nested_deeper_than_it_is_read_is_a_request_error(self):
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)
        limit = json_codec.MAX_DEPTH

        def post(path, text):
            connection = harness.connection()
            self.addCleanup(connection.close)
            connection.request(
                "POST", path, text.encode(), {"Content-Type": "application/json"}
            )
            response = connection.getresponse()
            payload = json.loads(response.read())
            return response.status, payload.get("error") and payload["error"]["message"]

        def arrays(depth):
            return "[" * depth + "]" * depth

        def with_field(body, value):
            return json.dumps(body)[:-1] + f',"extra":{value}}}'

        def history(arguments):
            call = {"id": "c1", "type": "function"}
            call["function"] = {"name": "f", "arguments": arguments}
            assistant = {"role": "assistant", "content": "", "tool_calls": [call]}
            tool = {"role": "tool", "tool_call_id": "c1", "content": "ok"}
            messages = [{"role": "user", "content": "Hi"}, assistant, tool]
            return json.dumps(chat_body(messages=messages))

        def responses(depth):
            # An input item's field, three levels inside the body.
            item = {"type": "message", "role": "user", "content": "Hi"}
            item = with_field(item, arrays(depth - 3))
            return f'{{"model":"test-model","input":[{item}]}}'

        chat, invalid = "/v1/chat/completions", (400, "invalid JSON request body")
        objects = '{"a":' * (limit - 1) + "{}" + "}" * (limit - 1)
        for path, text, expected in (
            (chat, with_field(chat_body(), arrays(limit - 1)), (200, None)),
            (chat, with_field(chat_body(), arrays(limit)), invalid),
            (chat, with_field(chat_body(), arrays(10_000)), invalid),
            (chat, history(objects), (200, None)),
            # Arguments too deep to read stay text, as any that are not an
            # object do.
            (chat, history(arrays(10_000)), (200, None)),
            ("/v1/responses", responses(limit), (200, None)),
            ("/v1/responses", responses(2000), invalid),
        ):
            with self.subTest(path=path, size=len(text)):
                self.assertEqual(post(path, text), expected)

    def test_mask_byte_payload_round_trips(self):
        response = wire.MaskResponseFrame(
            1, 2, array.array("I", (0, 1, 0xFFFFFFFF, 42)).tobytes(), (0, 7, 3, 9)
        )
        encoded = wire.serialize_message(response)
        ((decoded, raw),) = native_peer.ClientFrameReader().feed(encoded)
        self.assertEqual(raw, encoded)
        self.assertEqual(decoded, response)

    def test_unacknowledged_cancel_fails_generation_and_releases_calls(self):
        def answer_status(process, message):
            if isinstance(message, wire.StatusRequestFrame):
                process.send(native_peer.status_event(message.correlation_id))

        factory = FakeFactory(answer_status)
        engine = runtime.MultiplexedRuntime(process_factory=factory, eager_start=True)
        self.addCleanup(engine.close)
        engine._thresholds = dataclasses.replace(
            engine._thresholds, end_acknowledgement=0.02
        )
        # The liveness probe of the pending call checks the end's deadline.
        with mock.patch.object(supervision, "LIVENESS_INTERVAL_SECONDS", 0.01):
            call = engine.submit(request(10))
            call.cancel()
            with self.assertRaisesRegex(runtime.EngineUnhealthy, "acknowledge"):
                call.result(1)
        self.assertTrue(call.done)

    def test_priority_validation_and_responses_forwarding(self):
        harness = self.harness(FakeRuntime())
        for value in ("urgent", 0, None, []):
            with self.assertRaisesRegex(api.APIError, "priority"):
                harness.app.prepare(chat_body(priority=value), deadline=FOREVER)
        job, _ = responses_dialect.prepare(
            harness.app,
            responses_body(priority="foreground"),
            deadline=FOREVER,
            reserve_input=reserve_unbounded,
        )
        self.assertEqual(job.priority, wire.RequestPriority.FOREGROUND)


if __name__ == "__main__":
    unittest.main()
