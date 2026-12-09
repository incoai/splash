import io
import json
import os
import unittest
from dataclasses import replace
from unittest import mock

import transformers

from dev.tests import server_fixtures as fixtures
from server import protocol as wire
from server import server
from server.backend import ThinkingEndError, thinking_end_tokens
from server.chat_format import FLINT, INKLING2, QWEN

THINK_END_TOKEN_ID, TOOL_CALL_OPEN_TOKEN_ID = QWEN.think_end_id, QWEN.call_open_id

TOOLS = [{"type": "function", "function": {"name": "weather"}}]


def budget(tokens, also_ends=THINK_END_TOKEN_ID, end=(THINK_END_TOKEN_ID,)):
    return wire.ThinkingBudget(tokens, end, also_ends)


class ThinkingTokenBudgetTests(unittest.TestCase):
    def harness(self, **options):
        runtime = fixtures.FakeRuntime()
        harness = fixtures.Harness(runtime, **options)
        self.addCleanup(harness.close)
        return harness, runtime

    def post(self, harness, path, body):
        status, _, payload = harness.request("POST", path, body)
        self.assertEqual(status, 200, payload)

    def refused(self, harness, path, body, message):
        status, _, payload = harness.request("POST", path, body)
        self.assertEqual(status, 400, payload)
        error = json.loads(payload)["error"]
        self.assertEqual(error["message"], message)

    def frames(self, runtime):
        return [request.frame.thinking_budget for request in runtime.requests]

    def test_chat_and_responses_carry_the_budget_of_a_thinking_request(self):
        harness, runtime = self.harness()
        for budget_tokens in (0, 7, None, -1):
            self.post(
                harness,
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=32, thinking_token_budget=budget_tokens),
            )
            self.post(
                harness,
                "/v1/responses",
                fixtures.responses_body(
                    max_output_tokens=32, thinking_token_budget=budget_tokens
                ),
            )
        self.assertEqual(
            self.frames(runtime),
            [budget(0)] * 2 + [budget(7)] * 2 + [None] * 4,
        )

    def test_the_server_default_applies_unless_the_request_sets_a_budget(self):
        harness, runtime = self.harness(default_thinking_token_budget=5)
        for fields in ({}, {"thinking_token_budget": None}):
            self.post(
                harness,
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=32, **fields),
            )
        for budget_tokens in (9, -1):
            self.post(
                harness,
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=32, thinking_token_budget=budget_tokens),
            )
        self.assertEqual(self.frames(runtime), [budget(5), budget(5), budget(9), None])

    def test_only_a_budget_below_the_output_limit_of_a_thinking_request_counts(self):
        harness, runtime = self.harness(default_thinking_token_budget=5)
        # Thinking off has no block to close, and a budget the output limit
        # reaches first closes nothing.
        self.post(
            harness,
            "/v1/chat/completions",
            fixtures.chat_body(max_tokens=32, reasoning_effort="none"),
        )
        for max_tokens, expected in ((5, None), (6, budget(5))):
            self.post(
                harness,
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=max_tokens),
            )
        self.assertEqual(self.frames(runtime), [None, None, budget(5)])

    def test_strict_thinking_ends_a_thinking_request_s_thinking_at_its_close(self):
        strict = wire.RequestFlag.STRICT_THINKING

        def sent(runtime):
            return [
                (request.frame.flags & strict, request.frame.thinking_budget)
                for request in runtime.requests
            ]

        harness, runtime = self.harness(strict_thinking=True)
        # Without a budget, the thinking takes one of the whole output, which
        # gives the engine its end; a budget of its own stands.
        for fields in ({}, {"thinking_token_budget": 7}):
            self.post(
                harness,
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=32, **fields),
            )
        # Thinking off, and output that ignores its stop tokens, think as the
        # model does.
        for fields in ({"reasoning_effort": "none"}, {"ignore_eos": True}):
            self.post(
                harness,
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=32, **fields),
            )
        self.assertEqual(
            sent(runtime),
            [(strict, budget(32)), (strict, budget(7)), (0, None), (0, None)],
        )
        # Off by default.
        harness, runtime = self.harness()
        self.post(harness, "/v1/chat/completions", fixtures.chat_body(max_tokens=32))
        self.assertEqual(sent(runtime), [(0, None)])

    def test_thinking_keeps_its_share_of_the_room_the_context_leaves(self):
        harness, runtime = self.harness()
        self.post(harness, "/v1/chat/completions", fixtures.chat_body())
        room = runtime.requests[0].frame.logical_max_output_tokens
        # The budget keeps the share of the room it had of the limit, a limit
        # past the budget plus the room counting as the budget plus the room:
        # under a limit between the room and the budget plus the room it keeps
        # its share of that limit, and a room four times the budget keeps the
        # same budget under a limit of four times the room as under 2**31 - 1.
        # A budget at the limit, or at the room where the request sets no
        # limit, caps nothing; one below the room there stays whole.
        share = budget(room // 4 * room // (room // 4 + room))
        for fields in (
            {"max_tokens": 2 * room, "thinking_token_budget": room},
            {"max_tokens": 3 * room // 2, "thinking_token_budget": room},
            {"max_tokens": 4 * room, "thinking_token_budget": room // 4},
            {"max_tokens": 2**31 - 1, "thinking_token_budget": room // 4},
            {"max_tokens": 2 * room, "thinking_token_budget": 2 * room},
            {"thinking_token_budget": room},
            {"thinking_token_budget": room - 1},
        ):
            self.post(harness, "/v1/chat/completions", fixtures.chat_body(**fields))
        self.assertEqual(
            self.frames(runtime)[1:],
            [
                budget(room // 2),
                budget(room * room // (3 * room // 2)),
                share,
                share,
                None,
                None,
                budget(room - 1),
            ],
        )

    def test_a_call_opening_also_ends_thinking_where_a_call_may_follow(self):
        harness, runtime = self.harness()
        for choice in ("auto", "none"):
            self.post(
                harness,
                "/v1/chat/completions",
                fixtures.chat_body(
                    max_tokens=32,
                    tools=TOOLS,
                    tool_choice=choice,
                    thinking_token_budget=3,
                ),
            )
        self.assertEqual(
            self.frames(runtime), [budget(3, TOOL_CALL_OPEN_TOKEN_ID), budget(3)]
        )

    def test_a_budget_ends_with_the_servers_thinking_end(self):
        end = (14, 15, THINK_END_TOKEN_ID)
        harness, runtime = self.harness(thinking_end=end)
        for tools in ({}, {"tools": TOOLS}):
            self.post(
                harness,
                "/v1/chat/completions",
                fixtures.chat_body(max_tokens=32, thinking_token_budget=3, **tools),
            )
        self.assertEqual(
            self.frames(runtime),
            [budget(3, end=end), budget(3, TOOL_CALL_OPEN_TOKEN_ID, end)],
        )

    def test_reasoning_tokens_count_the_end_before_its_close(self):
        # What the engine returns under a budget of 3 that ends with "first
        # second\n" and then </think>, the fake vocabulary's token 26: three
        # thinking tokens, the end, then the answer.
        end = (14, 15, 26)
        output = [[1, 1, 1], list(end), [27]]
        runtime = fixtures.FakeRuntime(*(fixtures.Plan(output) for _ in range(4)))
        harness = fixtures.Harness(
            runtime, thinking_end=end, chat_format=replace(QWEN, think_end_id=26)
        )
        self.addCleanup(harness.close)
        chat = fixtures.chat_body(max_tokens=32, thinking_token_budget=3)
        responses = fixtures.responses_body(
            max_output_tokens=32, thinking_token_budget=3
        )
        usages = []
        for path, body, stream in (
            ("/v1/chat/completions", chat, False),
            ("/v1/chat/completions", chat, True),
            ("/v1/responses", responses, False),
            ("/v1/responses", responses, True),
        ):
            if stream:
                body = {**body, "stream": True}
                if path == "/v1/chat/completions":
                    body["stream_options"] = {"include_usage": True}
            status, _, payload = harness.request("POST", path, body)
            self.assertEqual(status, 200, payload)
            if not stream:
                usages.append(json.loads(payload)["usage"])
            elif path == "/v1/chat/completions":
                usages.append(fixtures.stream_events(payload)[-1]["usage"])
            else:
                events = fixtures.response_events(payload)
                usages.append(events[-1]["response"]["usage"])
        self.assertEqual(self.frames(runtime), [budget(3, 26, end)] * 4)
        self.assertEqual(
            [usage["completion_tokens_details"] for usage in usages[:2]]
            + [usage["output_tokens_details"] for usage in usages[2:]],
            [{"reasoning_tokens": 5}] * 4,
        )

    def test_a_think_end_after_the_forced_end_is_dropped_from_the_answer(self):
        # Under a budget of 3 the engine ends the thinking with "first
        # second\n" and </think> (the fake vocabulary's 26). A model may write
        # </think> again in its answer; only that tag is dropped.
        end = (14, 15, 26)
        output = [[1, 1, 1], list(end), [27], [26], [27]]
        runtime = fixtures.FakeRuntime(*(fixtures.Plan(output) for _ in range(4)))
        harness = fixtures.Harness(
            runtime, thinking_end=end, chat_format=replace(QWEN, think_end_id=26)
        )
        self.addCleanup(harness.close)
        chat = fixtures.chat_body(max_tokens=32, thinking_token_budget=3)
        responses = fixtures.responses_body(
            max_output_tokens=32, thinking_token_budget=3
        )
        answers = []
        for path, body, stream in (
            ("/v1/chat/completions", chat, False),
            ("/v1/chat/completions", chat, True),
            ("/v1/responses", responses, False),
            ("/v1/responses", responses, True),
        ):
            if stream:
                body = {**body, "stream": True}
            status, _, payload = harness.request("POST", path, body)
            self.assertEqual(status, 200, payload)
            if path == "/v1/chat/completions":
                if stream:
                    answers.append(
                        "".join(
                            choice["delta"].get("content") or ""
                            for chunk in fixtures.stream_events(payload)
                            for choice in chunk["choices"]
                        )
                    )
                else:
                    answers.append(
                        json.loads(payload)["choices"][0]["message"]["content"]
                    )
            else:
                response = (
                    fixtures.response_events(payload)[-1]["response"]
                    if stream
                    else json.loads(payload)
                )
                answers.append(
                    "".join(
                        part["text"]
                        for item in response["output"]
                        if item["type"] == "message"
                        for part in item["content"]
                    )
                )
        self.assertEqual(self.frames(runtime), [budget(3, 26, end)] * 4)
        self.assertEqual(answers, ["answer\nanswer\n"] * 4)

    def test_a_budget_must_be_a_non_negative_integer_or_minus_one(self):
        harness, runtime = self.harness()
        for value in (-2, 1.5, "8", True, [8]):
            for path, body in (
                ("/v1/chat/completions", fixtures.chat_body()),
                ("/v1/responses", fixtures.responses_body()),
                ("/v1/completions", {"model": "test-model", "prompt": "Hi"}),
            ):
                with self.subTest(path=path, value=value):
                    self.refused(
                        harness,
                        path,
                        {**body, "thinking_token_budget": value},
                        "thinking_token_budget must be a non-negative integer "
                        "or -1 for no cap",
                    )
        self.assertEqual(runtime.requests, [])

    def test_text_completions_refuse_a_budget(self):
        harness, runtime = self.harness(default_thinking_token_budget=5)
        completion = {"model": "test-model", "prompt": "Hi", "max_tokens": 4}
        self.refused(
            harness,
            "/v1/completions",
            {**completion, "thinking_token_budget": 8},
            "thinking_token_budget is not supported for text completions",
        )
        for fields in (
            {},
            {"thinking_token_budget": None},
            {"thinking_token_budget": -1},
        ):
            self.post(harness, "/v1/completions", {**completion, **fields})
        self.assertEqual(self.frames(runtime), [None] * 3)

    def test_messages_enabled_thinking_caps_thinking_at_its_budget_tokens(self):
        harness, runtime = self.harness(
            default_thinking_token_budget=5, max_context=4096
        )
        for thinking in (
            {"type": "enabled", "budget_tokens": 1024},
            {"type": "adaptive"},
            {"type": "disabled"},
        ):
            self.post(
                harness,
                "/v1/messages",
                fixtures.anthropic_body(max_tokens=2048, thinking=thinking),
            )
        self.assertEqual(self.frames(runtime), [budget(1024), budget(5), None])

    def test_messages_budget_tokens_follow_the_messages_rules(self):
        harness, runtime = self.harness(max_context=4096)
        for budget_tokens, message in (
            (None, "thinking.budget_tokens must be an integer of at least 1024"),
            (1023, "thinking.budget_tokens must be an integer of at least 1024"),
            (True, "thinking.budget_tokens must be an integer of at least 1024"),
        ):
            with self.subTest(budget_tokens=budget_tokens):
                thinking = {"type": "enabled"}
                if budget_tokens is not None:
                    thinking["budget_tokens"] = budget_tokens
                self.refused(
                    harness,
                    "/v1/messages",
                    fixtures.anthropic_body(max_tokens=2048, thinking=thinking),
                    message,
                )
        self.assertEqual(runtime.requests, [])

    def test_messages_budget_tokens_at_or_above_max_tokens_set_no_cap(self):
        # Messages allows such a budget with interleaved thinking, and one the
        # output limit reaches first closes nothing.
        harness, runtime = self.harness(
            default_thinking_token_budget=5, max_context=4096
        )
        for budget_tokens in (2047, 2048, 4096):
            body = fixtures.anthropic_body(
                max_tokens=2048,
                thinking={"type": "enabled", "budget_tokens": budget_tokens},
            )
            for path in ("/v1/messages", "/v1/messages/count_tokens"):
                with self.subTest(budget_tokens=budget_tokens, path=path):
                    self.post(harness, path, body)
        self.assertEqual(self.frames(runtime), [budget(2047), None, None])


class ThinkingEndTextTests(unittest.TestCase):
    # How the tokenizer encodes each text; its added tokens are the close of
    # thinking, a call's opening and the end of a turn.
    ENCODINGS = {
        "Time is up.\n</think>": [14, 15, THINK_END_TOKEN_ID],
        "\n</think>": [198, THINK_END_TOKEN_ID],
        "</think>": [THINK_END_TOKEN_ID],
        "longest": [14] * 63 + [THINK_END_TOKEN_ID],
        "": [],
        "Time is up.": [14, 15],
        "</think>\n\n": [THINK_END_TOKEN_ID, 271],
        "<tool_call></think>": [TOOL_CALL_OPEN_TOKEN_ID, THINK_END_TOKEN_ID],
        "<|im_end|></think>": [248046, THINK_END_TOKEN_ID],
        "too long": [14] * 64 + [THINK_END_TOKEN_ID],
    }

    def tokenizer(self):
        return mock.Mock(
            encode=mock.Mock(side_effect=lambda text, **_: self.ENCODINGS[text]),
            added_tokens_decoder=dict.fromkeys(
                (THINK_END_TOKEN_ID, TOOL_CALL_OPEN_TOKEN_ID, 248046)
            ),
        )

    def test_without_a_text_thinking_ends_at_its_close(self):
        tokenizer = self.tokenizer()
        # The engine then selects the close alone, the job's chat format's.
        self.assertIsNone(thinking_end_tokens(tokenizer, None, QWEN))
        tokenizer.encode.assert_not_called()

    def test_a_text_ends_with_the_close_and_holds_no_other_special_token(self):
        for text in ("Time is up.\n</think>", "</think>", "longest"):
            with self.subTest(text=text):
                tokenizer = self.tokenizer()
                self.assertEqual(
                    thinking_end_tokens(tokenizer, text, QWEN),
                    tuple(self.ENCODINGS[text]),
                )
                tokenizer.encode.assert_called_once_with(text, add_special_tokens=False)
        for text in (
            "",
            "Time is up.",
            "</think>\n\n",
            "<tool_call></think>",
            "<|im_end|></think>",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ThinkingEndError) as raised:
                    thinking_end_tokens(self.tokenizer(), text, QWEN)
                self.assertEqual(
                    str(raised.exception),
                    f"the thinking end {text!r} must end with </think> and hold no "
                    "other special token",
                )
        with self.assertRaises(ThinkingEndError) as raised:
            thinking_end_tokens(self.tokenizer(), "too long", QWEN)
        self.assertEqual(
            str(raised.exception),
            "the thinking end 'too long' takes 65 tokens; the most is 64",
        )

    def test_a_text_s_think_end_is_the_close_of_a_model_that_closes_otherwise(self):
        # The app passes one text to every model: Inkling 2 closes its
        # thinking with <|end_message|>, which the text's </think> stands
        # for, as does that close written out.
        close = INKLING2.think_end_id
        encodings = {
            "Time is up.\n<|end_message|>": [14, 15, close],
            "Time is up.": [14, 15],
        }
        tokenizer = mock.Mock(
            encode=mock.Mock(side_effect=lambda text, **_: encodings[text]),
            added_tokens_decoder=dict.fromkeys((close,)),
        )
        for text in ("Time is up.\n</think>", "Time is up.\n<|end_message|>"):
            with self.subTest(text=text):
                self.assertEqual(
                    thinking_end_tokens(tokenizer, text, INKLING2), (14, 15, close)
                )
        with self.assertRaises(ThinkingEndError) as raised:
            thinking_end_tokens(tokenizer, "Time is up.", INKLING2)
        self.assertEqual(
            str(raised.exception),
            "the thinking end 'Time is up.' must end with </think> and hold no "
            "other special token",
        )

    def start(self, *flags, app=False):
        """Runs main() with these flags up to a native worker that never
        becomes ready, started by the app (SPLASH_APP_PID) where `app`: its
        stderr, and the native runtime's and backend's types."""
        with mock.patch.dict(os.environ):
            # The default ignores the caller's setting.
            os.environ.pop("SPLASH_THINKING_END_TEXT", None)
            args = server.parse_args(["model", "--model", "owner/model", *flags])
        http = mock.Mock()
        with (
            mock.patch.dict(os.environ),
            mock.patch.object(server, "_stop_with"),
            mock.patch.object(server, "parse_args", return_value=args),
            fixtures.unprepared_hold(),
            mock.patch.object(server.signal, "signal"),
            mock.patch.object(server, "load_thinking_key", return_value=None),
            mock.patch.object(
                transformers.AutoTokenizer,
                "from_pretrained",
                return_value=self.tokenizer(),
            ),
            mock.patch.object(server, "validate_tokenizer"),
            # Qwen's templates close a reasoning with a line break.
            mock.patch.object(
                server,
                "ChatTemplates",
                **{"return_value.select.return_value.thinking_end": "\n</think>"},
            ),
            mock.patch.object(server, "FrontendServer", return_value=http),
            mock.patch.object(
                server.engine_runtime,
                "MultiplexedRuntime",
                **{"return_value.wait_ready.return_value": False},
            ) as native,
            mock.patch.object(server, "NativeBackend") as backend,
            mock.patch.object(server, "ConstraintFactory"),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            mock.patch("sys.stdout", new_callable=io.StringIO),
            self.assertRaises(SystemExit) as raised,
        ):
            os.environ.pop("SPLASH_APP_PID", None)
            if app:
                os.environ["SPLASH_APP_PID"] = str(os.getpid())
            server.main()
        self.assertEqual(raised.exception.code, 1)
        http.server_activate.assert_not_called()
        fixtures.console_written()
        return stderr.getvalue(), native, backend

    def test_startup_refuses_a_text_and_stops_the_engine_it_started(self):
        # A Qwen model refuses a text it cannot use whether splash serve or
        # the app (SPLASH_APP_PID) gives it.
        for app in (False, True):
            with self.subTest(app=app):
                stderr, native, _ = self.start(
                    "--thinking-end-text=Time is up.", app=app
                )
                self.assertIn(
                    "the thinking end 'Time is up.' must end with </think> and hold "
                    "no other special token",
                    stderr,
                )
                self.assertNotIn("left out", stderr)
                # The engine starts before the tokenizer loads; the refusal
                # stops it before it is waited for.
                native.return_value.start.assert_called_once_with()
                native.return_value.close.assert_called_once_with()
                native.return_value.wait_ready.assert_not_called()

    def test_inkling_2_or_flint_started_by_the_app_leaves_out_a_text_it_cannot_use(
        self,
    ):
        # The app passes its one text to every model: Inkling 2 takes a Qwen
        # text's </think> as its close, <|end_message|>; a text it or Flint
        # cannot end thinking with leaves its close, and a line says why, but
        # stops splash serve given it, as it stops a Qwen model the app starts.
        encodings = {
            "Time is up.\n<|end_message|>": [14, 15, INKLING2.think_end_id],
            "Time is up.\n</think>": [14, 15, FLINT.think_end_id],
            "Time is up.": [14, 15],
            "Too long.\n<|end_message|>": [*range(64), INKLING2.think_end_id],
            "Too long.\n</think>": [*range(64), FLINT.think_end_id],
        }
        refusals = {
            "Time is up.": "must end with </think> and hold no other special token",
            "Too long.\n</think>": "takes 65 tokens; the most is 64",
        }
        for name, chat_format in (("Inkling 2", INKLING2), ("Flint", FLINT)):
            tokenizer = mock.Mock(
                encode=mock.Mock(side_effect=lambda text, **_: encodings[text]),
                added_tokens_decoder=dict.fromkeys((chat_format.think_end_id,)),
            )
            with (
                self.subTest(model=name),
                mock.patch.dict(os.environ, {"SPLASH_APP_PID": str(os.getpid())}),
                mock.patch.object(server, "print_status") as status,
            ):
                self.assertEqual(
                    server._thinking_end(
                        tokenizer, "Time is up.\n</think>", chat_format
                    ),
                    (14, 15, chat_format.think_end_id),
                )
                status.assert_not_called()
                for text, why in refusals.items():
                    status.reset_mock()
                    self.assertIsNone(
                        server._thinking_end(tokenizer, text, chat_format)
                    )
                    status.assert_called_once_with(
                        "Warning · the Thinking end text is left out: the thinking "
                        f"end {text!r} {why}",
                        error=True,
                    )
                with self.assertRaises(ThinkingEndError):
                    server._thinking_end(tokenizer, "Time is up.", QWEN)
                os.environ.pop("SPLASH_APP_PID")
                with self.assertRaises(ThinkingEndError):
                    server._thinking_end(tokenizer, "Time is up.", chat_format)

    def test_unset_a_budget_ends_thinking_as_the_template_closes_it(self):
        # A text outranks the template's close.
        for flags, end in (
            ((), (198, THINK_END_TOKEN_ID)),
            (("--thinking-end-text=</think>",), (THINK_END_TOKEN_ID,)),
        ):
            with self.subTest(flags=flags):
                _, _, backend = self.start(*flags)
                self.assertEqual(backend.call_args.kwargs["thinking_end"], end)


if __name__ == "__main__":
    unittest.main()
