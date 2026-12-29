import unittest

from dev.tests.server_fixtures import (
    FakeConstraintFactory,
    FakeRuntime,
    Harness,
    Plan,
    function_tool,
)
from server import protocol as wire

CHAT = ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]})
COMPLETION = ("/v1/completions", {"prompt": "Hi"})
IGNORE_EOS = wire.RequestFlag.IGNORE_END_OF_SEQUENCE


class IgnoreEosTests(unittest.TestCase):
    def harness(self, *plans, **options):
        runtime = FakeRuntime(*plans)
        harness = Harness(runtime, **options)
        self.addCleanup(harness.close)
        return harness, runtime

    def test_chat_and_text_completions_carry_the_request_flag(self):
        harness, runtime = self.harness(
            *(Plan([[4]], reason="length") for _ in range(6))
        )
        for path, body in (CHAT, COMPLETION):
            for fields in ({}, {"ignore_eos": False}, {"ignore_eos": True}):
                with self.subTest(path=path, fields=fields):
                    choice = harness.post(path, {**body, "max_tokens": 1, **fields})[
                        "choices"
                    ][0]
                    self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(
            [request.frame.flags for request in runtime.requests],
            [0, 0, IGNORE_EOS] * 2,
        )

    def test_value_must_be_a_boolean(self):
        harness, runtime = self.harness()
        for path, body in (CHAT, COMPLETION):
            # A null ignore_eos is one left out.
            for value in (1, "true", {}):
                with self.subTest(path=path, value=value):
                    payload = harness.post(
                        path, {**body, "ignore_eos": value}, status=400
                    )
                    self.assertEqual(
                        payload["error"]["message"],
                        "ignore_eos must be a boolean",
                    )
        self.assertEqual(runtime.requests, [])

    def test_grammar_constrained_generation_rejects_it(self):
        # The grammar decides where constrained output ends.
        factory = FakeConstraintFactory()
        harness, runtime = self.harness(
            Plan([[4]]), Plan([[4]]), constraint_factory=factory
        )
        tools = [function_tool("weather")]
        schema = {"type": "json_schema", "json_schema": {"schema": {}}}
        for fields in (
            {"tools": tools, "tool_choice": "none"},
            {"tools": tools, "tool_choice": "required"},
            {"tools": tools, "parallel_tool_calls": False},
            {"response_format": schema},
            {"response_format": {"type": "json_object"}},
        ):
            with self.subTest(fields=fields):
                payload = harness.post(
                    CHAT[0], {**CHAT[1], **fields, "ignore_eos": True}, status=400
                )
                self.assertEqual(
                    payload["error"]["message"],
                    "ignore_eos cannot be combined with constrained tool calls, "
                    "tool_choice none or structured output",
                )
        self.assertEqual((runtime.requests, factory.grammars), ([], []))
        # Unconstrained text ignores end-of-sequence, and so do unconstrained calls.
        for fields in ({"response_format": {"type": "text"}}, {"tools": tools}):
            with self.subTest(fields=fields):
                harness.post(CHAT[0], {**CHAT[1], **fields, "ignore_eos": True})
                self.assertEqual(runtime.requests[-1].frame.flags, IGNORE_EOS)
                self.assertEqual(
                    runtime.requests[-1].frame.constraint, wire.ConstraintMode.NONE
                )
        self.assertEqual(factory.grammars, [])


if __name__ == "__main__":
    unittest.main()
