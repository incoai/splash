import unittest
from unittest import mock

from dev.tests.server_fixtures import (
    FOREVER,
    FakeRuntime,
    FakeTokenizer,
    HarnessTestCase,
    anthropic_body,
    chat_body,
    make_frontend,
    responses_body,
)
from install import families
from server import backend as backend_api
from server import protocol as native_wire
from server import request_fields
from server import server as serve_main

# Every generation API: its path, and a request of its own.
GENERATION_APIS = {
    "chat": ("/v1/chat/completions", chat_body),
    "text completion": (
        "/v1/completions",
        lambda **fields: {"model": "test-model", "prompt": "hello", **fields},
    ),
    "responses": (
        "/v1/responses",
        lambda **fields: responses_body(store=False, **fields),
    ),
    "messages": ("/v1/messages", anthropic_body),
}


class SamplingTests(HarnessTestCase):
    def test_sampling_fields_reach_the_engine_and_are_validated_per_field(self):
        """Messages too, of which Anthropic defines three."""
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for api, (path, body) in GENERATION_APIS.items():
            with self.subTest(api=api):
                self.check_sampling_fields(harness, runtime, path, body)

    def check_sampling_fields(self, harness, runtime, path, body):
        # Qwen's non-thinking sampling, penalties beyond it, and min_p up to its limit.
        accepted = (
            (
                {
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                    "presence_penalty": 1.5,
                    "repetition_penalty": 1.0,
                },
                {"min_p": 0.0},
            ),
            ({"repetition_penalty": 1.1}, {"min_p": None}),
            ({"repetition_penalty": 2.5, "frequency_penalty": -2}, {}),
            (
                {"presence_penalty": 2, "frequency_penalty": 2, "top_k": 32},
                {"repetition_penalty": None},
            ),
            ({"repetition_penalty": 1e-40, "frequency_penalty": 0.25}, {}),
            ({"temperature": 0.7, "min_p": 0.25}, {}),
            ({"min_p": 1}, {}),
        )
        for fields, neutral in accepted:
            with self.subTest(fields=fields):
                runtime.requests.clear()
                harness.post(path, body(**fields, **neutral))
                sampling = runtime.requests[0].frame.sampling
                for name, value in fields.items():
                    self.assertEqual(getattr(sampling, name), value)
        # A nonzero temperature below 0.01 samples at 0.01; zero stays greedy.
        for temperature, sampled in (
            (1e-46, 0.01),
            (1e-40, 0.01),
            (2.0**-126, 0.01),
            (0.005, 0.01),
            (0.01, 0.01),
            (0.0, 0.0),
        ):
            with self.subTest(temperature=temperature):
                runtime.requests.clear()
                harness.post(path, body(temperature=temperature))
                self.assertEqual(
                    runtime.requests[0].frame.sampling.temperature, sampled
                )
        refused = (
            ({"temperature": 2.5}, "temperature must be a number in [0, 2]"),
            ({"temperature": -0.5}, "temperature must be a number in [0, 2]"),
            ({"temperature": 1e300}, "temperature must be a number in [0, 2]"),
            ({"top_p": 0}, "top_p must be a number in (0, 1]"),
            ({"top_p": 1e-46}, "top_p must be a number in (0, 1]"),
            ({"min_p": 1.5}, "min_p must be a number in [0, 1]"),
            ({"min_p": -0.1}, "min_p must be a number in [0, 1]"),
            ({"min_p": "0.1"}, "min_p must be a number in [0, 1]"),
            ({"min_p": True}, "min_p must be a number in [0, 1]"),
            ({"presence_penalty": 2.5}, "presence_penalty must be a number in [-2, 2]"),
            (
                {"presence_penalty": False},
                "presence_penalty must be a number in [-2, 2]",
            ),
            (
                {"frequency_penalty": -3},
                "frequency_penalty must be a number in [-2, 2]",
            ),
            ({"frequency_penalty": "1"}, "frequency_penalty must be a number"),
            ({"repetition_penalty": 0}, "repetition_penalty must be a positive number"),
            (
                {"repetition_penalty": -1},
                "repetition_penalty must be a positive number",
            ),
            ({"repetition_penalty": 1e-46}, "repetition_penalty must be a positive"),
            ({"repetition_penalty": 1e39}, "repetition_penalty must be a positive"),
            (
                {"repetition_penalty": True},
                "repetition_penalty must be a positive number",
            ),
            ({"logit_bias": {"1": 2}}, "logit_bias is not supported"),
        )
        for fields, message in refused:
            with self.subTest(fields=fields):
                runtime.requests.clear()
                payload = harness.post(path, body(**fields), status=400)
                self.assertIn(message, payload["error"]["message"])
                self.assertEqual(runtime.requests, [])

    def test_top_k_takes_any_positive_integer_and_0_or_minus_1_disables_it(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        # 0, -1 and a top_k past the vocabulary keep every token: 0 in the frame.
        for top_k, sent in (
            (1, 1),
            (33, 33),
            (1000, 1000),
            (0, 0),
            (-1, 0),
            (2**40, 0xFFFFFFFF),
        ):
            with self.subTest(top_k=top_k):
                runtime.requests.clear()
                harness.chat(top_k=top_k)
                self.assertEqual(runtime.requests[0].frame.sampling.top_k, sent)
        for top_k in (-2, 2.5, True, "20"):
            with self.subTest(top_k=top_k):
                runtime.requests.clear()
                payload = harness.post(
                    "/v1/chat/completions", chat_body(top_k=top_k), status=400
                )
                self.assertEqual(
                    payload["error"]["message"],
                    "top_k must be 0 or -1 (disabled) or a positive integer",
                )
                self.assertEqual(runtime.requests, [])

    def test_every_generation_api_takes_chats_generation_fields(self):
        """None is dropped, those Anthropic does not define included."""
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        # A value apart from its default for every field.
        sampling = {
            "temperature": 0.5,
            "top_p": 0.5,
            "top_k": 5,
            "presence_penalty": 1.5,
            "frequency_penalty": 0.5,
            "repetition_penalty": 1.05,
            "min_p": 0.25,
        }
        self.assertEqual(tuple(sampling), native_wire.SAMPLING_FIELDS)
        fields = sampling | {
            "logit_bias": {},
            "ignore_eos": True,
            "seed": 7,
            "priority": "background",
            "cache_salt": "salt",
        }
        self.assertEqual(set(fields), set(request_fields.CHAT_GENERATION_FIELDS))
        # A value of each field that Chat refuses.
        refused = {
            "temperature": (2.5, "temperature must be a number in [0, 2]"),
            "top_p": (0, "top_p must be a number in (0, 1]"),
            "top_k": (-2, "top_k must be 0 or -1 (disabled) or a positive integer"),
            "logit_bias": ({"1": 2}, "logit_bias is not supported"),
            "ignore_eos": ("true", "ignore_eos must be a boolean"),
            "seed": (1.5, "seed must be a 64-bit integer"),
            "priority": (
                "urgent",
                "priority must be foreground, normal, or background",
            ),
            "cache_salt": ("", "cache_salt must be a non-empty string"),
            "presence_penalty": (3, "presence_penalty must be a number in [-2, 2]"),
            "frequency_penalty": (-3, "frequency_penalty must be a number in [-2, 2]"),
            "repetition_penalty": (0, "repetition_penalty must be a positive number"),
            "min_p": (2, "min_p must be a number in [0, 1]"),
        }
        self.assertEqual(set(refused), set(fields))
        for api, (path, body) in GENERATION_APIS.items():
            with self.subTest(api=api):
                runtime.requests.clear()
                harness.post(path, body(**fields))
                frame = runtime.requests[0].frame
                self.assertEqual(
                    frame.sampling, native_wire.SamplingParameters(**sampling)
                )
                self.assertTrue(
                    frame.flags & native_wire.RequestFlag.IGNORE_END_OF_SEQUENCE
                )
                self.assertEqual(
                    (frame.seed, frame.priority, frame.cache_salt),
                    (
                        7,
                        native_wire.RequestPriority.BACKGROUND,
                        request_fields.cache_salt({"cache_salt": "salt"}),
                    ),
                )
                for name, (value, message) in refused.items():
                    with self.subTest(field=name):
                        runtime.requests.clear()
                        payload = harness.post(path, body(**{name: value}), status=400)
                        self.assertEqual(payload["error"]["message"], message)
                        self.assertEqual(runtime.requests, [])

    def test_a_familys_sampling_is_what_a_request_may_send(self):
        # Else every request that leaves the field out would be refused.
        tokenizer = FakeTokenizer()
        for defaults in ({"top_p": 0}, {"top_k": 1.5}):
            with self.subTest(defaults=defaults):
                with self.assertRaisesRegex(ValueError, "invalid sampling default"):
                    make_frontend(
                        tokenizer,
                        max_context=128,
                        request_timeout=1,
                        vision=True,
                        sampling_defaults=defaults,
                    )

    def test_a_request_without_a_seed_gets_a_random_one(self):
        tokenizer = FakeTokenizer()
        backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(backend.close)
        app = make_frontend(
            tokenizer, backend, max_context=128, request_timeout=1, vision=True
        )
        with mock.patch("server.frontend.secrets.randbits", return_value=123):
            job = app.prepare(chat_body(), deadline=FOREVER)
            self.assertEqual(job.seed, 123)
            # -1 asks for a random seed; another negative one is its 64 bits.
            for seed, expected in (
                (-1, 123),
                (-2, 2**64 - 2),
                (-(2**63), 2**63),
                (2**64 - 1, 2**64 - 1),
            ):
                with self.subTest(seed=seed):
                    job = app.prepare(chat_body(seed=seed), deadline=FOREVER)
                    self.assertEqual(job.seed, expected)

    def test_sampling_defaults_layer_over_the_familys_published_sampling(self):
        family = mock.Mock(sampling=families.SamplingDefaults(1.0, 0.95, 20))
        for pairs, expected in (
            # None given: the family's alone.
            ([], {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}),
            # A field the family sets is replaced, one it leaves out is
            # added, and of two pairs for one name the last wins.
            (
                [("temperature", 0.6), ("presence_penalty", 1.5), ("temperature", 0.5)],
                {
                    "temperature": 0.5,
                    "top_p": 0.95,
                    "top_k": 20,
                    "min_p": 0.0,
                    "presence_penalty": 1.5,
                },
            ),
        ):
            with self.subTest(pairs=pairs):
                args = mock.Mock(sampling_default=pairs)
                self.assertEqual(serve_main._sampling_defaults(family, args), expected)

    def test_thinking_off_samples_as_thinking_on(self):
        """Through every API and every way it turns thinking off."""
        cases = (
            ("/v1/chat/completions", chat_body(), None),
            ("/v1/chat/completions", chat_body(reasoning_effort="high"), True),
            ("/v1/chat/completions", chat_body(reasoning_effort="none"), False),
            ("/v1/chat/completions", chat_body(enable_thinking=False), False),
            (
                "/v1/chat/completions",
                chat_body(chat_template_kwargs={"enable_thinking": False}),
                False,
            ),
            (
                "/v1/responses",
                responses_body(store=False, reasoning={"effort": "high"}),
                True,
            ),
            (
                "/v1/responses",
                responses_body(store=False, reasoning={"effort": "none"}),
                False,
            ),
            (
                "/v1/messages",
                anthropic_body(
                    thinking={"type": "enabled", "budget_tokens": 1024}, max_tokens=1100
                ),
                True,
            ),
            ("/v1/messages", anthropic_body(thinking={"type": "disabled"}), False),
        )
        qwen = [f for f in families.FAMILIES if f.chat_format is families.QWEN]
        self.assertIn(families.QWEN3_5_122B_SAMPLING, [f.sampling for f in qwen])
        for family in qwen:
            args = mock.Mock(sampling_default=[])
            harness = self.harness(
                sampling_defaults=serve_main._sampling_defaults(family, args)
            )
            runtime = harness.backend.runtime
            expected = (
                family.sampling.temperature,
                family.sampling.top_p,
                family.sampling.top_k,
            )
            for path, body, thinks in cases:
                with self.subTest(family=family.name, path=path, body=body):
                    body = {**body}
                    body.pop("temperature")
                    runtime.requests.clear()
                    harness.post(path, body)
                    template = harness.tokenizer.templates[-1][1]
                    self.assertEqual(template.get("enable_thinking"), thinks)
                    sampling = runtime.requests[-1].frame.sampling
                    self.assertEqual(
                        (sampling.temperature, sampling.top_p, sampling.top_k),
                        expected,
                    )


if __name__ == "__main__":
    unittest.main()
