import hashlib
import json
import os
import unittest
from unittest import mock

from dev.tests.server import test_partial_tool_output as partial
from dev.tests.server_fixtures import (
    FOREVER,
    FakeRuntime,
    FakeTokenizer,
    Harness,
    HarnessTestCase,
    Plan,
    anthropic_body,
    chat_body,
    responses_body,
)
from server import backend as backend_api
from server import output as model_output
from server import server as serve_main

PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/responses")


def _expected_call_id(seed: int, index: int) -> str:
    digest = hashlib.sha256(f"{seed}:{index}".encode()).hexdigest()[:16]
    return f"call_{digest}"


def _tool_call_ids(path: str, payload: bytes, stream: bool) -> list[str]:
    if path == "/v1/chat/completions":
        if not stream:
            message = json.loads(payload)["choices"][0]["message"]
            return [call["id"] for call in message.get("tool_calls", [])]
        return [
            call["id"]
            for chunk in partial.events(payload)
            for choice in chunk["choices"]
            for call in choice["delta"].get("tool_calls", [])
            if "id" in call
        ]
    if path == "/v1/messages":
        blocks = (
            [
                event["content_block"]
                for event in partial.events(payload)
                if event["type"] == "content_block_start"
            ]
            if stream
            else json.loads(payload)["content"]
        )
        return [block["id"] for block in blocks if block["type"] == "tool_use"]
    response = (
        partial.events(payload)[-1]["response"] if stream else json.loads(payload)
    )
    return [
        item["call_id"]
        for item in response["output"]
        if item["type"] == "function_call"
    ]


class DeterministicReplayTests(HarnessTestCase):
    def test_default_seed_applies_when_omitted_and_allows_explicit_override(self):
        tokenizer = FakeTokenizer()
        backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(backend.close)
        app = self._make_frontend(tokenizer, backend, default_seed=42)
        with mock.patch("server.frontend.secrets.randbits", return_value=999):
            omitted = app.prepare(chat_body(), deadline=FOREVER)
            explicit = app.prepare(chat_body(seed=7), deadline=FOREVER)
            negative = app.prepare(chat_body(seed=-2), deadline=FOREVER)
            random_explicit = app.prepare(chat_body(seed=-1), deadline=FOREVER)
        self.assertEqual((omitted.seed, omitted.seeded), (42, True))
        self.assertEqual((explicit.seed, explicit.seeded), (7, True))
        self.assertEqual((negative.seed, negative.seeded), (2**64 - 2, True))
        self.assertEqual((random_explicit.seed, random_explicit.seeded), (999, False))

    def test_invalid_default_seed_is_rejected(self):
        tokenizer = FakeTokenizer()
        backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(backend.close)
        for bad in (True, -1, 2**64):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self._make_frontend(tokenizer, backend, default_seed=bad)

    def _make_frontend(self, tokenizer, backend, **options):
        from dev.tests.server_fixtures import make_frontend

        return make_frontend(
            tokenizer, backend, "test-model", 128, 1, 2, vision=True, **options
        )

    def test_seeded_requests_emit_identical_tool_call_ids_across_all_dialects(self):
        text = partial.PARIS + partial.ROME
        tokenizer, token_ids = partial.character_tokenizer(text)
        expected = [_expected_call_id(42, 0), _expected_call_id(42, 1)]
        for path in PATHS:
            for stream in (False, True):
                for mode in ("explicit_seed", "default_seed"):
                    with self.subTest(path=path, stream=stream, mode=mode):
                        plans = [
                            Plan([[token_ids[ch]] for ch in text], reason="stop")
                            for _ in range(2)
                        ]
                        harness = Harness(
                            FakeRuntime(*plans),
                            tokenizer=tokenizer,
                            max_context=8192,
                            default_seed=42 if mode == "default_seed" else None,
                        )
                        try:
                            body = partial.weather_request(path, stream, False)
                            if mode == "explicit_seed":
                                body = body | {"seed": 42}
                            s1, _, p1 = harness.request("POST", path, body)
                            s2, _, p2 = harness.request("POST", path, body)
                        finally:
                            harness.close()
                        self.assertEqual((s1, s2), (200, 200))
                        ids1 = _tool_call_ids(path, p1, stream)
                        ids2 = _tool_call_ids(path, p2, stream)
                        self.assertEqual(ids1, expected)
                        self.assertEqual(ids2, expected)

    def test_unseeded_requests_keep_monotonic_request_scoped_tool_call_ids(self):
        text = partial.PARIS + partial.ROME
        tokenizer, token_ids = partial.character_tokenizer(text)
        for path in PATHS:
            with self.subTest(path=path):
                plans = [
                    Plan([[token_ids[ch]] for ch in text], reason="stop")
                    for _ in range(2)
                ]
                harness = Harness(
                    FakeRuntime(*plans), tokenizer=tokenizer, max_context=8192
                )
                try:
                    body = partial.weather_request(path, False, False)
                    s1, _, p1 = harness.request("POST", path, body)
                    s2, _, p2 = harness.request("POST", path, body)
                finally:
                    harness.close()
                self.assertEqual((s1, s2), (200, 200))
                ids1 = _tool_call_ids(path, p1, False)
                ids2 = _tool_call_ids(path, p2, False)
                self.assertEqual(len(ids1), 2)
                self.assertEqual(len(ids2), 2)
                self.assertNotEqual(ids1, ids2)
                self.assertTrue(all(cid.count("_") == 2 for cid in ids1 + ids2))

    def test_explicit_random_seed_minus_one_overrides_server_default_seed(self):
        text = partial.PARIS
        tokenizer, token_ids = partial.character_tokenizer(text)
        plans = [
            Plan([[token_ids[ch]] for ch in text], reason="stop") for _ in range(2)
        ]
        harness = Harness(
            FakeRuntime(*plans),
            tokenizer=tokenizer,
            max_context=8192,
            default_seed=42,
        )
        self.addCleanup(harness.close)
        s1, _, p1 = harness.request(
            "POST",
            "/v1/chat/completions",
            partial.weather_request("/v1/chat/completions", False, False)
            | {"seed": -1},
        )
        s2, _, p2 = harness.request(
            "POST",
            "/v1/chat/completions",
            partial.weather_request("/v1/chat/completions", False, False)
            | {"seed": -1},
        )
        self.assertEqual((s1, s2), (200, 200))
        ids1 = _tool_call_ids("/v1/chat/completions", p1, False)
        ids2 = _tool_call_ids("/v1/chat/completions", p2, False)
        self.assertNotEqual(ids1[0], _expected_call_id(42, 0))
        self.assertNotEqual(ids1, ids2)

    def test_projector_direct_call_seed_matches_spec(self):
        projector = model_output.StreamingToolCallProjector(
            partial.weather_policy(),
            "req_99",
            syntax=partial.QWEN_XML,
            call_seed=12345,
        )
        projector.put(partial.PARIS + partial.ROME)
        _, calls, _ = projector.finish(False)
        self.assertEqual(
            [c["id"] for c in calls],
            [_expected_call_id(12345, 0), _expected_call_id(12345, 1)],
        )

    def test_all_three_dialects_accept_optional_seed_field(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for path, body in (
            ("/v1/chat/completions", chat_body(seed=1337)),
            ("/v1/responses", responses_body(store=False, seed=1337)),
            ("/v1/messages", anthropic_body(seed=1337)),
        ):
            with self.subTest(path=path):
                runtime.requests.clear()
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, 200, payload)
                self.assertEqual(runtime.requests[0].frame.seed, 1337)

    def test_server_parse_args_accepts_default_seed_flag_and_env(self):
        required = ["model", "--model", "owner/repo"]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPLASH_DEFAULT_SEED", None)
            self.assertIsNone(serve_main.parse_args(required).default_seed)
            os.environ["SPLASH_DEFAULT_SEED"] = "42"
            self.assertEqual(serve_main.parse_args(required).default_seed, 42)
            self.assertEqual(
                serve_main.parse_args([*required, "--default-seed", "99"]).default_seed,
                99,
            )


if __name__ == "__main__":
    unittest.main()
