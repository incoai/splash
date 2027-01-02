"""Mistral 5's chat format: its prompts, its calls that nothing closes and their grammar."""

import json
import re
import unittest
from dataclasses import replace

from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_quoted_tokens import served
from dev.tests.tool_output import Reader, put, streamed_arguments, tool_policy
from server import constraints, tool_schema
from server import protocol as wire
from server.chat_format import NEMOCHONK
from server.dialects import scoring
from server.errors import APIError

CITY = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
SCHEMAS = {"weather": CITY, "time": {"type": "object"}}
SETTINGS = '[MODEL_SETTINGS]{"reasoning_effort": "%s"}[/MODEL_SETTINGS]'


def family():
    return next(each for each in served() if each.name == "nemochonk")


def user(text):
    return {"role": "user", "content": text}


def called(*calls, **message):
    """An assistant's message with the calls (id, name, arguments)."""
    return (
        {"role": "assistant", "content": ""}
        | message
        | {
            "tool_calls": [
                {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
                for i, n, a in calls
            ]
        }
    )


def result(call_id, text):
    return {"role": "tool", "tool_call_id": call_id, "content": text}


class PromptTests(unittest.TestCase):
    def prompt(self, messages, app=None, **fields):
        fields = {"reasoning_effort": "low"} | fields
        job = family().job({"messages": messages} | fields, app)
        return family().decode(job.prompt_tokens)

    def test_a_conversation_is_laid_out_as_mistral_common_lays_it_out(self):
        paris, now = ("a", "weather", '{"city": "Paris"}'), ("b", "time", "{}")
        asked, more = "ask[/INST]", "[INST]more[/INST]"
        said = {"role": "assistant", "content": "said"}
        system = {"role": "system", "content": "now"}
        for messages, expected in (
            ([user("ask"), said, user("more")], f"{asked}said</s>{more}"),
            # Reasoning stays in the history, before the text and the calls.
            (
                [user("ask"), said | {"reasoning_content": "why"}, user("more")],
                f"{asked}[THINK]why[/THINK]said</s>{more}",
            ),
            (
                [user("ask"), called(paris, reasoning="why"), result("a", "sun")],
                f"{asked}[THINK]why[/THINK][TOOL_CALLS]weather[ARGS]"
                '{"city": "Paris"}</s>[TOOL_RESULTS]sun[/TOOL_RESULTS]',
            ),
            # Results come in their calls' order, and one may lack its call.
            (
                [user("ask"), called(paris, now), result("b", "1"), result("a", "sun")],
                f'{asked}[TOOL_CALLS]weather[ARGS]{{"city": "Paris"}}[TOOL_CALLS]time'
                "[ARGS]{}</s>[TOOL_RESULTS]sun[/TOOL_RESULTS]"
                "[TOOL_RESULTS]1[/TOOL_RESULTS]",
            ),
            # A call whose arguments are no object stays the call that the model wrote.
            (
                [user("ask"), called(("a", "time", '{"a": "b"c"}'), now)]
                + [result("a", "error"), result("b", "1")],
                f'{asked}[TOOL_CALLS]time[ARGS]{{"a": "b"c"}}[TOOL_CALLS]time[ARGS]{{}}'
                "</s>[TOOL_RESULTS]error[/TOOL_RESULTS][TOOL_RESULTS]1[/TOOL_RESULTS]",
            ),
            (
                [user("ask"), said, result("a", "ok"), user("more")],
                f"{asked}said</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]{more}",
            ),
            # Calls of one id take its results in turn, and the last one any more.
            (
                [user("ask"), called(now, ("a", "time", "{}"), now)]
                + [result(*each) for each in ("x0", "b1", "b3", "a2", "b4")],
                f"{asked}{'[TOOL_CALLS]time[ARGS]{}' * 3}</s>"
                + "".join(f"[TOOL_RESULTS]{n}[/TOOL_RESULTS]" for n in "12340"),
            ),
            (
                [user("ask"), called(now), user("more")],
                f"{asked}[TOOL_CALLS]time[ARGS]{{}}</s>{more}",
            ),
            (
                [user("ask"), said, called(now, content="and"), result("b", "1")],
                f"{asked}said\n\nand[TOOL_CALLS]time[ARGS]{{}}</s>"
                "[TOOL_RESULTS]1[/TOOL_RESULTS]",
            ),
            (
                [user("ask"), {"role": "assistant", "content": ""}, user("more")],
                f"{asked}</s>{more}",
            ),
            # A system message past the head is told as the user's.
            ([user("ask"), system, said], "ask\n\nnow[/INST]said</s>"),
            (
                [user("ask"), called(now), result("b", "1"), system, system, said],
                f"{asked}[TOOL_CALLS]time[ARGS]{{}}</s>[TOOL_RESULTS]1[/TOOL_RESULTS]"
                "[INST]now\n\nnow[/INST]said</s>",
            ),
            (
                [user("ask"), said, system, user("more")],
                f"{asked}said</s>[INST]now\n\nmore[/INST]",
            ),
            ([user("ask"), said, system], f"{asked}said</s>[INST]now[/INST]"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    self.prompt(messages), f"<s>{SETTINGS % 'low'}[INST]{expected}"
                )

    def test_tools_and_the_effort_stand_before_the_first_question(self):
        system, tool = {"role": "system", "content": "Be brief."}, {"name": "time"}
        options = {"tools": [{"type": "function", "function": tool}]}
        prompt = (
            "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]"
            '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "time", '
            '"description": "", "parameters": {}}}][/AVAILABLE_TOOLS]'
            f"{SETTINGS}[INST]Hi[/INST]"
        )
        # A custom template that would tell the model any effort, too.
        source = family().chat_format.template
        lenient = source.replace("not in ['low', 'high', 'max']", "is none")
        self.assertNotEqual(lenient, source)
        for app in (family().frontend(), family().frontend(lenient)):
            for effort, level in (
                (None, "high"),
                ("none", "low"),
                ("minimal", "low"),
                ("low", "low"),
                ("medium", "high"),
                ("xhigh", "max"),
                ("max", "max"),
            ):
                told = prompt % level
                sent = {"reasoning_effort": effort}
                for fields in (sent, {"chat_template_kwargs": sent}):
                    with self.subTest(app=app, fields=fields):
                        self.assertEqual(
                            self.prompt([system, user("Hi")], app, **fields, **options),
                            told,
                        )
            self.assertEqual(
                app.reasoning,
                {
                    "thinks": True,
                    "efforts": ["low", "high", "max"],
                    "default": "high",
                    "off": False,
                },
            )
            self.assertEqual(
                app.effort_aliases,
                {"none": "low", "minimal": "low", "medium": "high", "xhigh": "max"},
            )
        job = family().job({"messages": [system, user("Hi")]} | options)
        self.assertEqual(job.prompt_tokens[job.head_tokens], family().added["[INST]"])

    def test_an_answer_s_schema_stands_among_the_settings(self):
        schema = {"type": "object", "properties": {"b": {}, "a": {}}}
        told = '[MODEL_SETTINGS]{"json_schema": %s, "reasoning_effort": "low"}'
        wrapper = {"name": "answer", "strict": True, "schema": schema}
        for asked, expected in (
            ({"type": "json_schema", "json_schema": wrapper}, json.dumps(schema)),
            ({"type": "json_object"}, '{"type": "object"}'),
        ):
            with self.subTest(asked=asked):
                self.assertIn(
                    told % expected,
                    self.prompt([user("ask")], response_format=asked),
                )

    def test_messages_of_one_role_render_as_one(self):
        def text(value):
            return {"type": "text", "text": value}

        image = {"type": "image"}
        for contents, expected in (
            (["a", "b"], "a\n\nb"),
            ([[text("a"), text("b")], [text("c")]], "ab\n\nc"),
            # A turn's only image stands before its text, unless text follows it.
            ([[text("a"), image]], "[IMG]a"),
            ([[text("a"), image, text("b")]], "a[IMG]b"),
            (["a", [image, image]], "a[IMG][IMG]"),
        ):
            with self.subTest(contents=contents):
                rendered = family().tokenizer.apply_chat_template(
                    [{"role": "user", "content": content} for content in contents],
                    chat_template=family().chat_format.template,
                    tokenize=False,
                )
                self.assertTrue(rendered.endswith(f"[INST]{expected}[/INST]"), rendered)

    def test_a_score_is_read_past_an_empty_block_of_reasoning(self):
        judged, _ = scoring.prepare_judgment(
            family().app,
            fixtures.judgment_body(),
            deadline=fixtures.FOREVER,
            disconnected=fixtures.stays_connected,
        )
        text = family().decode(judged.prompt_tokens)
        self.assertIn(SETTINGS % "low", text)
        self.assertTrue(text.endswith("[/INST][THINK][/THINK]"), text)

    def test_an_image_is_refused(self):
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}
        with self.assertRaisesRegex(APIError, "image input is not supported"):
            self.prompt([user([part])])

    def test_preserve_thinking_false_drops_only_earlier_turns_reasoning(self):
        paris, now = ("a", "weather", '{"city": "Paris"}'), ("b", "time", "{}")
        asked, more = "ask[/INST]", "[INST]more[/INST]"
        said = {"role": "assistant", "content": "said"}
        later = {"role": "system", "content": "now"}
        head = f"<s>{SETTINGS % 'low'}[INST]"
        cases = (
            (
                [user("ask"), said | {"reasoning_content": "why"}, user("more")],
                f"{head}{asked}[THINK]why[/THINK]said</s>{more}",
                f"{head}{asked}said</s>{more}",
            ),
            # Earlier turns drop reasoning while the active tool loop keeps it.
            (
                [
                    user("ask"),
                    called(paris, reasoning="first"),
                    result("a", "sun"),
                    said | {"reasoning_content": "done"},
                    user("more"),
                    called(now, reasoning="second"),
                    result("b", "1"),
                ],
                f"{head}{asked}[THINK]first[/THINK][TOOL_CALLS]weather[ARGS]"
                '{"city": "Paris"}</s>[TOOL_RESULTS]sun[/TOOL_RESULTS]'
                f"[THINK]done[/THINK]said</s>{more}"
                "[THINK]second[/THINK][TOOL_CALLS]time[ARGS]{}</s>"
                "[TOOL_RESULTS]1[/TOOL_RESULTS]",
                f"{head}{asked}[TOOL_CALLS]weather[ARGS]"
                '{"city": "Paris"}</s>[TOOL_RESULTS]sun[/TOOL_RESULTS]'
                f"said</s>{more}"
                "[THINK]second[/THINK][TOOL_CALLS]time[ARGS]{}</s>"
                "[TOOL_RESULTS]1[/TOOL_RESULTS]",
            ),
            # A later system message is told as the user's and starts a new turn.
            (
                [
                    user("ask"),
                    called(paris, reasoning="first"),
                    result("a", "sun"),
                    later,
                    called(now, reasoning="second"),
                    result("b", "1"),
                ],
                f"{head}{asked}[THINK]first[/THINK][TOOL_CALLS]weather[ARGS]"
                '{"city": "Paris"}</s>[TOOL_RESULTS]sun[/TOOL_RESULTS]'
                "[INST]now[/INST][THINK]second[/THINK][TOOL_CALLS]time[ARGS]{}</s>"
                "[TOOL_RESULTS]1[/TOOL_RESULTS]",
                f"{head}{asked}[TOOL_CALLS]weather[ARGS]"
                '{"city": "Paris"}</s>[TOOL_RESULTS]sun[/TOOL_RESULTS]'
                "[INST]now[/INST][THINK]second[/THINK][TOOL_CALLS]time[ARGS]{}</s>"
                "[TOOL_RESULTS]1[/TOOL_RESULTS]",
            ),
            # Consecutive assistant messages before the last user drop reasoning and keep their gap.
            (
                [
                    user("ask"),
                    {"role": "assistant", "reasoning_content": "r1", "content": "a"},
                    {"role": "assistant", "reasoning_content": "r2", "content": "b"},
                    user("more"),
                ],
                f"{head}{asked}[THINK]r1[/THINK]a[THINK]r2[/THINK]b</s>{more}",
                f"{head}{asked}a\n\nb</s>{more}",
            ),
            # A trailing later system message also drops earlier turns' reasoning.
            (
                [user("ask"), said | {"reasoning_content": "why"}, later],
                f"{head}{asked}[THINK]why[/THINK]said</s>[INST]now[/INST]",
                f"{head}{asked}said</s>[INST]now[/INST]",
            ),
        )
        for messages, kept, dropped in cases:
            for fields, expected in (
                ({}, kept),
                ({"preserve_thinking": None}, kept),
                ({"preserve_thinking": True}, kept),
                ({"chat_template_kwargs": {"preserve_thinking": None}}, kept),
                ({"chat_template_kwargs": {"preserve_thinking": True}}, kept),
                ({"preserve_thinking": False}, dropped),
                ({"chat_template_kwargs": {"preserve_thinking": False}}, dropped),
            ):
                with self.subTest(fields=fields, expected=expected):
                    self.assertEqual(self.prompt(messages, **fields), expected)
        # Direct template rendering without a user message keeps reasoning.
        no_user = family().tokenizer.apply_chat_template(
            [later, said | {"reasoning_content": "why"}],
            chat_template=family().chat_format.template,
            tokenize=False,
            preserve_thinking=False,
        )
        self.assertEqual(
            no_user, "<s>[SYSTEM_PROMPT]now[/SYSTEM_PROMPT][THINK]why[/THINK]said</s>"
        )
        with self.assertRaisesRegex(
            APIError, "preserve_thinking must be true or false"
        ):
            self.prompt(
                [user("ask")], chat_template_kwargs={"preserve_thinking": "yes"}
            )


class ReadingTests(unittest.TestCase):
    def read(self, text, size=None, incomplete=False, streaming=False):
        reader = Reader(
            tool_policy(SCHEMAS), "0abc", chat_format=NEMOCHONK, streaming=streaming
        )
        pieces = [text[at : at + size] for at in range(0, len(text), size)]
        reasoning, content, calls, events = reader.read(pieces, incomplete)
        self.assertEqual(
            streamed_arguments(events),
            "".join(call["function"]["arguments"] for call in calls),
        )
        functions = [call["function"] for call in calls]
        return reasoning, content, [(f["name"], f["arguments"]) for f in functions]

    def test_an_answer_and_its_calls_read_as_written_in_any_pieces(self):
        braces = '{"city": "a}] {\\"b\\": 1"}'
        laid_out = '{\n  "city": "\\u0041"\n}'
        for text, expected in (
            ("Hello", ("", "Hello", [])),
            ("[THINK]Look.[/THINK]Hello", ("Look.", "Hello", [])),
            ("[THINK][/THINK]Hello", ("", "Hello", [])),
            (
                f"So.[TOOL_CALLS]weather[ARGS]{braces}[TOOL_CALLS]weather[ARGS]{laid_out}",
                ("", "So.", [("weather", braces), ("weather", laid_out)]),
            ),
            # A call ends the reasoning it opens in.
            ("[THINK]Look.[TOOL_CALLS]time[ARGS]{}", ("Look.", "", [("time", "{}")])),
            ("[TOOL_CALLS]time[ARGS]", ("", "", [("time", "{}")])),
            (
                f"[THINK]So.[/THINK]\n[TOOL_CALLS]weather[ARGS]{braces}"
                "[TOOL_CALLS]time[ARGS]{}",
                ("So.", "", [("weather", braces), ("time", "{}")]),
            ),
            # What follows a call's object is text again.
            (
                "So.[TOOL_CALLS]time[ARGS]{}\n\nDone. [TOOL_CALLS]time[ARGS]{ }}",
                ("", "So.\n\nDone. }", [("time", "{}"), ("time", "{ }")]),
            ),
            (
                f"[THINK]Look.[TOOL_CALLS]weather[ARGS]{braces}\nWait.[/THINK]So.",
                ("Look.\nWait.", "So.", [("weather", braces)]),
            ),
            ("Look: time[ARGS]{}", ("", "Look: time[ARGS]{}", [])),
            ("tide[ARGS]{}", ("", "tide[ARGS]{}", [])),
            ("time", ("", "time", [])),
            # What is no name, or no object after it, is text.
            ("[TOOL_CALLS]time{}", ("", "[TOOL_CALLS]time{}", [])),
            ("[TOOL_CALLS]time[ARGS]now", ("", "[TOOL_CALLS]time[ARGS]now", [])),
        ):
            for size in range(1, len(text) + 1):
                for streaming in (False, True):
                    with self.subTest(text=text, size=size, streaming=streaming):
                        self.assertEqual(
                            self.read(text, size, streaming=streaming), expected
                        )

    def test_a_stream_gives_arguments_that_do_not_parse_as_written(self):
        # The client refuses the call and the model goes on; as text it would end the turn.
        text = '[TOOL_CALLS]time[ARGS]{"a[TOOL_CALLS]time[ARGS]{}'
        whole = ("time", "{}")
        for streaming, expected in (
            (False, ("", '[TOOL_CALLS]time[ARGS]{"a', [whole])),
            (True, ("", "", [("time", '{"a'), whole])),
        ):
            for size in range(1, len(text) + 1):
                with self.subTest(size=size, streaming=streaming):
                    self.assertEqual(
                        self.read(text, size, streaming=streaming), expected
                    )

    def test_a_call_is_sent_whole_once_it_ends(self):
        call = '[TOOL_CALLS]weather[ARGS]{"city": "Paris"}'
        reader = Reader(tool_policy(SCHEMAS), chat_format=NEMOCHONK, streaming=True)
        self.assertEqual(put(reader, call, 1), [])
        self.assertEqual([kind for kind, _ in put(reader, call)], ["tool", "tool"])
        self.assertEqual(self.read(call[:-1], 1, incomplete=True), ("", "", []))

    def test_calls_differ_in_nine_letters_of_their_ids(self):
        reader = Reader(tool_policy(SCHEMAS), "0abcde", chat_format=NEMOCHONK)
        put(reader, "[TOOL_CALLS]time[ARGS]{}" * 11)
        _, calls, _ = reader.finish()
        kept = {re.sub("[^a-zA-Z0-9]", "", call["id"])[:9] for call in calls}
        self.assertEqual(len(kept), 11)


class GrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, cls.chat_format = family().tokenizer, family().chat_format
        stop = cls.tokenizer.convert_tokens_to_ids("</s>")
        ready = wire.ReadyEvent(4, 4096, False, len(cls.tokenizer), 9, (stop,))
        cls.factory = constraints.ConstraintFactory(
            constraints.ConstraintFactory.table(
                cls.tokenizer, cls.chat_format, ready.vocabulary_size
            ),
            ready,
        )

    def accepts(self, text, choice, parallel=True, strict=True, schema=None):
        tools = [
            {
                "type": "function",
                "function": {"name": name, "parameters": parameters, "strict": strict},
            }
            for name, parameters in SCHEMAS.items()
            if not strict or name == "weather"
        ]
        policy = tool_schema.normalize_tools(tools, choice, parallel)[1]
        grammar = tool_schema.tool_grammar(
            policy, False, schema, chat_format=self.chat_format
        )
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        matcher = self.factory.create(grammar).matcher
        return matcher.consume_tokens(tokens) and matcher.is_accepting()

    def test_calls_end_a_turn_and_take_their_tool_s_arguments(self):
        call = '[TOOL_CALLS]weather[ARGS]{"city": "Zürich"}'
        free = '[TOOL_CALLS]time[ARGS]{"any": [1]}'
        for text, options, accepted in (
            (call, {"choice": "required"}, True),
            (f"[THINK]So.[/THINK]{call}{call}", {"choice": "required"}, True),
            (call + call, {"choice": "required", "parallel": False}, False),
            (f"{call}Done.", {"choice": "required"}, False),
            (f"Look.{call}", {"choice": "required"}, False),
            ('[TOOL_CALLS]weather[ARGS]{"time": 2}', {"choice": "required"}, False),
            (free, {"choice": "required", "strict": False}, True),
            ("Hello", {"choice": "auto"}, True),
            (f"Look.{call}{call}", {"choice": "auto"}, True),
            (f"Look.{call}", {"choice": "auto", "parallel": False}, True),
            (f"{call}Done.", {"choice": "auto"}, False),
            ('{"a":1}', {"choice": "auto", "schema": {"type": "object"}}, True),
            (call, {"choice": "auto", "schema": {"type": "object"}}, True),
        ):
            with self.subTest(text=text, options=options):
                self.assertEqual(self.accepts(text, **options), accepted)

    def test_a_tokenizer_that_lacks_a_tag_of_calls_is_refused(self):
        constraints.validate_tokenizer(self.tokenizer, self.chat_format)
        syntax = replace(self.chat_format.call_syntax, name_close_id=1)
        with self.assertRaisesRegex(constraints.TokenizerContractError, "ARGS"):
            constraints.validate_tokenizer(
                self.tokenizer, replace(self.chat_format, call_syntax=syntax)
            )


class ServingTests(fixtures.HarnessTestCase):
    def test_a_request_at_none_may_reason_and_call(self):
        output = '[THINK]Hm.[/THINK]Look.[TOOL_CALLS]weather[ARGS]{"city": "Paris"}'
        tokens = family().tokenizer.encode(output, add_special_tokens=False)
        harness = self.harness(
            fixtures.FakeRuntime(fixtures.Plan([tokens])),
            tokenizer=family().tokenizer,
            chat_format=family().chat_format,
            max_context=4096,
        )
        tool = {"type": "function", "function": {"name": "weather", "parameters": CITY}}
        body = fixtures.chat_body(tools=[tool], reasoning_effort="none")
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        message = json.loads(payload)["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "Hm.")
        self.assertEqual(message["content"], "Look.")
        self.assertEqual(len(message["tool_calls"]), 1)

    def test_a_budget_of_0_leaves_the_block_it_always_opens(self):
        # Kept from opening one, it wrote its reasoning as the answer.
        tokens = family().tokenizer.encode(
            "[THINK]H[/THINK]4", add_special_tokens=False
        )
        runtime = fixtures.FakeRuntime(*[fixtures.Plan([tokens])] * 2)
        harness = self.harness(
            runtime,
            tokenizer=family().tokenizer,
            chat_format=family().chat_format,
            max_context=4096,
        )
        for sent, limit in ((0, 1), (5, 5)):
            body = fixtures.chat_body(max_tokens=64, thinking_token_budget=sent)
            status, _, payload = harness.request("POST", "/v1/chat/completions", body)
            self.assertEqual(status, 200, payload)
            self.assertEqual(runtime.requests[-1].frame.thinking_budget.tokens, limit)


if __name__ == "__main__":
    unittest.main()
