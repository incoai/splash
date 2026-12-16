"""--strict-thinking auto, on and off: the requests whose thinking it holds to
the close, through each API, and what /status and the Done line count."""

import io
import json
import os
import unittest
from dataclasses import replace
from unittest import mock

from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_chat_formats import (
    flint_format,
    flint_tokenizer,
    inkling2_format,
    inkling2_tokenizer,
)
from server import diagnostics
from server import protocol as wire
from server import server as api
from server.chat_format import QWEN
from server.chat_templates import ChatTemplates

STRICT = wire.RequestFlag.STRICT_THINKING
PARAMETERS = {"type": "object", "properties": {"city": {"type": "string"}}}
# The weather tool as each API declares it.
CHAT_TOOL = {
    "type": "function",
    "function": {"name": "weather", "parameters": PARAMETERS},
}
RESPONSES_TOOL = {"type": "function", "name": "weather", "parameters": PARAMETERS}
MESSAGES_TOOL = {"name": "weather", "input_schema": PARAMETERS}
# The Qwen format over the fake vocabulary, whose </think> is token 26.
CHAT_FORMAT = replace(QWEN, think_end_id=26)


class StrictThinkingTests(fixtures.HarnessTestCase):
    def flags(self, runtime):
        return [bool(request.frame.flags & STRICT) for request in runtime.requests]

    def send(self, harness, requests):
        for path, body in requests:
            harness.request("POST", path, body)

    @mock.patch.dict(os.environ)
    def test_the_servers_start_with_it_off(self):
        os.environ.pop("SPLASH_STRICT_THINKING", None)
        # Off unless asked: a default does not change what the model writes.
        self.assertEqual(
            api.parse_args(["model", "--model", "owner/repo"]).strict_thinking, "off"
        )
        self.assertEqual(fixtures.main_args().strict_thinking, "off")

    def test_auto_holds_a_thinking_turn_that_may_call_a_tool_in_each_api(self):
        requests = [
            (
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=32, tools=[CHAT_TOOL]),
            ),
            (
                "/v1/responses",
                fixtures.responses_body(max_output_tokens=32, tools=[RESPONSES_TOOL]),
            ),
            (
                "/v1/messages",
                fixtures.anthropic_body(
                    max_tokens=32,
                    tools=[MESSAGES_TOOL],
                    thinking={"type": "adaptive"},
                ),
            ),
        ]
        # The default, off, holds none of them.
        for options, expected in (({"strict_thinking": "auto"}, True), ({}, False)):
            with self.subTest(options=options):
                runtime = fixtures.FakeRuntime()
                self.send(self.harness(runtime, **options), requests)
                self.assertEqual(self.flags(runtime), [expected] * 3)

    def test_auto_leaves_a_turn_that_calls_no_tool_as_the_model_ends_it(self):
        runtime = fixtures.FakeRuntime()
        harness = self.harness(runtime, strict_thinking="auto")
        self.send(
            harness,
            [
                # No tools, in each API.
                ("/v1/chat/completions", fixtures.chat_body(max_tokens=32)),
                ("/v1/responses", fixtures.responses_body(max_output_tokens=32)),
                (
                    "/v1/messages",
                    fixtures.anthropic_body(
                        max_tokens=32, thinking={"type": "adaptive"}
                    ),
                ),
                # Tools no call may name.
                (
                    "/v1/chat/completions",
                    fixtures.chat_body(
                        max_tokens=32, tools=[CHAT_TOOL], tool_choice="none"
                    ),
                ),
                (
                    "/v1/messages",
                    fixtures.anthropic_body(
                        max_tokens=32,
                        tools=[MESSAGES_TOOL],
                        tool_choice={"type": "none"},
                        thinking={"type": "adaptive"},
                    ),
                ),
                # Tools without thinking, and output that ignores its stops.
                (
                    "/v1/chat/completions",
                    fixtures.chat_body(
                        max_tokens=32, tools=[CHAT_TOOL], reasoning_effort="none"
                    ),
                ),
                (
                    "/v1/chat/completions",
                    fixtures.chat_body(
                        max_tokens=32, tools=[CHAT_TOOL], ignore_eos=True
                    ),
                ),
            ],
        )
        self.assertEqual(self.flags(runtime), [False] * 7)

    def test_output_under_a_grammar_is_the_grammars_to_end(self):
        # A grammar lets no stop token end thinking (tool_schema), in every
        # mode: a required or named call, one call at most, a strict tool and
        # a response format.
        strict_tool = {
            "type": "function",
            "function": {"name": "weather", "parameters": PARAMETERS, "strict": True},
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}},
        }
        bodies = [
            fixtures.chat_body(max_tokens=32, **fields)
            for fields in (
                {"tools": [CHAT_TOOL], "tool_choice": "required"},
                {
                    "tools": [CHAT_TOOL],
                    "tool_choice": {
                        "type": "function",
                        "function": {"name": "weather"},
                    },
                },
                {"tools": [CHAT_TOOL], "parallel_tool_calls": False},
                {"tools": [strict_tool]},
                {"tools": [CHAT_TOOL], "response_format": response_format},
                {"response_format": response_format},
            )
        ]
        for mode in ("auto", "on"):
            with self.subTest(mode=mode):
                # An answer a response format takes, after the plain ones.
                runtime = fixtures.FakeRuntime(
                    *(fixtures.Plan([[4]]) for _ in bodies[:-2]),
                    *(fixtures.Plan([[26, 10]]) for _ in bodies[-2:]),
                )
                harness = self.harness(
                    runtime,
                    chat_format=CHAT_FORMAT,
                    strict_thinking=mode,
                    constraint_factory=fixtures.FakeConstraintFactory(),
                )
                self.send(harness, [("/v1/chat/completions", body) for body in bodies])
                self.assertEqual(self.flags(runtime), [False] * len(bodies))

    def test_on_holds_every_thinking_request_and_off_none(self):
        requests = [
            ("/v1/chat/completions", fixtures.chat_body(max_tokens=32)),
            (
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=32, tools=[CHAT_TOOL]),
            ),
            (
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=32, reasoning_effort="none"),
            ),
        ]
        for mode, expected in (
            ("on", [True, True, False]),
            ("off", [False, False, False]),
        ):
            with self.subTest(mode=mode):
                runtime = fixtures.FakeRuntime()
                self.send(self.harness(runtime, strict_thinking=mode), requests)
                self.assertEqual(self.flags(runtime), expected)

    def test_status_and_the_done_line_count_it(self):
        records = []
        runtime = fixtures.FakeRuntime(
            # A turn with tools the output limit ends after its thinking,
            # one it ends inside it, and the same without tools; one the
            # model ends inside its thinking.
            fixtures.Plan([[1, 26, 27]], reason="length"),
            fixtures.Plan([[1]], reason="length"),
            fixtures.Plan([[1]], reason="length"),
            fixtures.Plan([[1]]),
        )
        harness = self.harness(
            runtime,
            chat_format=CHAT_FORMAT,
            request_logger=records.append,
            strict_thinking="auto",
        )
        tools = fixtures.chat_body(max_tokens=32, tools=[CHAT_TOOL])
        self.send(
            harness,
            [
                ("/v1/chat/completions", tools),
                ("/v1/chat/completions", tools),
                ("/v1/chat/completions", fixtures.chat_body(max_tokens=32)),
                ("/v1/chat/completions", fixtures.chat_body(max_tokens=32)),
            ],
        )
        status = json.loads(harness.request("GET", "/status")[2])
        self.assertEqual(
            status["strict_thinking"],
            {"mode": "auto", "requests": 2, "thinking_open_at_length": 2},
        )
        ends = [record for record in records if record["outcome"] != "started"]
        self.assertEqual(
            [
                (record.get("strict_thinking"), record.get("thinking_open_at_length"))
                for record in ends
            ],
            [(True, None), (True, True), (None, True), (None, None)],
        )
        with (
            mock.patch.object(diagnostics, "print_status") as printed,
            mock.patch("sys.stdout", io.StringIO()),
        ):
            for record in ends:
                diagnostics.print_request(record)
        lines = [call.args[0] for call in printed.call_args_list]
        self.assertEqual(
            [
                [part for part in line.split(" · ") if "thinking" in part]
                for line in lines
            ],
            [
                ["strict thinking"],
                ["strict thinking", "thinking open at length"],
                ["thinking open at length"],
                [],
            ],
        )


class ModelOpenedReasoningTests(unittest.TestCase):
    """Flint and Inkling 2, whose models open their own reasoning, which no
    prompt switches (prompt_switches_reasoning): the option acts on neither,
    and auto serves them as before, tools or not."""

    def test_a_model_that_opens_its_own_reasoning_is_never_held(self):
        flint, inkling = flint_tokenizer(), inkling2_tokenizer()
        for name, tokenizer, chat_format, templates in (
            ("Flint", flint, flint_format(flint), None),
            (
                "Inkling 2",
                inkling,
                inkling2_format(inkling),
                ChatTemplates(inkling, opens_own_message=True),
            ),
        ):
            for mode in ("auto", "on"):
                frontend = fixtures.make_frontend(
                    tokenizer,
                    None,
                    "test-model",
                    4096,
                    10,
                    2,
                    vision=False,
                    chat_format=chat_format,
                    chat_templates=templates,
                    strict_thinking=mode,
                )
                for tools in ([], [CHAT_TOOL]):
                    with self.subTest(family=name, mode=mode, tools=bool(tools)):
                        body = fixtures.chat_body(max_tokens=32)
                        if tools:
                            body["tools"] = tools
                        job = frontend.prepare(body, deadline=fixtures.FOREVER)
                        self.assertEqual(
                            (job.thinking, bool(job.flags & STRICT)), (False, False)
                        )


if __name__ == "__main__":
    unittest.main()
