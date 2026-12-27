"""Tekken chat, tool masks and image spans with a byte-only test vocabulary."""

import base64
import json
import re
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest import mock

from llguidance import LLMatcher

from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_images import png_bytes
from dev.tests.tool_output import Reader, put, streamed_arguments, tool_policy
from server import images, tool_schema
from server.chat_format import TEKKEN, TEKKEN_AFTER_TOOL
from server.dialects import scoring
from server.errors import APIError
from server.tekken import Tekken


def tokenizer(default="high", values=("low", "high", "max")):
    controls = {
        0: "<unk> <s> </s> [INST] [/INST] [AVAILABLE_TOOLS] [/AVAILABLE_TOOLS]",
        7: "[TOOL_RESULTS] [/TOOL_RESULTS] [TOOL_CALLS] [IMG] <pad> [IMG_BREAK] [IMG_END]",
        14: "[PREFIX] [MIDDLE] [SUFFIX] [SYSTEM_PROMPT] [/SYSTEM_PROMPT] [TOOL_CONTENT]",
        24: "[AUDIO] [BEGIN_AUDIO]",
        32: "[ARGS] [CALL_ID] [THINK] [/THINK] [MODEL_SETTINGS] [/MODEL_SETTINGS]",
    }
    names = [f"<SPECIAL_{i}>" for i in range(38)]
    for start, text in controls.items():
        names[start : start + len(text.split())] = text.split()
    vocab = [
        dict(
            rank=i, token_bytes=base64.b64encode(bytes([i])).decode(), token_str=chr(i)
        )
        for i in range(256)
    ]
    model = {
        "config": dict(
            pattern="(?s).",
            num_vocab_tokens=1256,
            default_vocab_size=1256,
            default_num_special_tokens=1000,
            version="v15",
        ),
        "vocab": vocab,
        "special_tokens": [
            dict(rank=i, token_str=name, is_control=True)
            for i, name in enumerate(names)
        ],
        "image": dict(image_patch_size=14, max_image_size=1540, spatial_merge_size=2),
        "model_settings_builder": {
            "reasoning_effort": dict(
                type="enum",
                accepts_none=True,
                default=default,
                values=values,
            )
        },
    }
    if values is None:
        model["model_settings_builder"] = {}
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "tekken.json"
        path.write_text(json.dumps(model))
        return Tekken(path)


class TekkenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tokenizer()
        cls.app = cls.frontend(8192)

    @classmethod
    def frontend(cls, max_context, *, tok=None, **options):
        tok = cls.tokenizer if tok is None else tok
        return fixtures.make_frontend(
            tok,
            None,
            "test-model",
            max_context,
            fixtures.FOREVER,
            1,
            vision=True,
            chat_format=TEKKEN,
            chat_templates=tok,
            image_format=images.PIXTRAL_IMAGES,
            **options,
        )

    def prepare(self, messages, **options):
        return self.app.prepare(
            dict(model="test-model", messages=messages, **options),
            deadline=fixtures.FOREVER,
        )

    def test_reasoning_default_comes_from_the_tokenizer(self):
        self.assertEqual(
            self.tokenizer.reasoning,
            {"thinks": True, "default": "high", "efforts": ["low", "high", "max"]},
        )
        for options in ({}, {"reasoning_effort": "high"}):
            with self.subTest(options=options):
                job = self.prepare([dict(role="user", content="Hello")], **options)
                self.assertTrue(job.thinking)
                self.assertEqual(list(job.prompt_tokens[-1:]), [34])
                self.assertIn(
                    '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]',
                    self.tokenizer.decode(list(job.prompt_tokens)),
                )
        for options in (
            {"reasoning_effort": "none"},
            {"enable_thinking": False},
            {"chat_template_kwargs": {"enable_thinking": False}},
        ):
            with self.subTest(options=options):
                job = self.prepare([dict(role="user", content="Hello")], **options)
                self.assertFalse(job.thinking)
                self.assertEqual(list(job.prompt_tokens[-2:]), [34, 35])

    def test_omitted_and_null_efforts_use_the_tokenizer_default(self):
        body = fixtures.chat_body()
        for default, app in (
            ("high", self.app),
            ("low", self.frontend(8192, tok=tokenizer("low"))),
        ):
            with self.subTest(default=default):
                self.assertEqual(
                    app.reasoning,
                    dict(thinks=True, default=default, efforts=["low", "high", "max"]),
                )
            explicit = app.prepare(
                dict(body, reasoning_effort=default), deadline=fixtures.FOREVER
            )
            for request in (
                body,
                dict(body, reasoning_effort=None),
                dict(body, enable_thinking=True),
            ):
                with self.subTest(default=default, request=request):
                    job = app.prepare(request, deadline=fixtures.FOREVER)
                    self.assertEqual(job.prompt_tokens, explicit.prompt_tokens)
                    self.assertEqual(list(job.prompt_tokens[-2:]), [4, 34])
                    self.assertTrue(job.thinking)
                    self.assertIsNone(job.reasoning.sent)
                    self.assertEqual(job.reasoning.effort, default)

    def test_declared_levels_take_precedence_over_aliases(self):
        app = self.frontend(8192, tok=tokenizer("medium", ["medium", "high"]))
        self.assertEqual(
            app.reasoning,
            dict(thinks=True, default="medium", efforts=["medium", "high"]),
        )
        body = fixtures.chat_body()
        job = app.prepare(body, deadline=fixtures.FOREVER)
        self.assertIn("medium", app.tokenizer.decode(list(job.prompt_tokens)))
        off = app.prepare(
            dict(body, reasoning_effort="none"), deadline=fixtures.FOREVER
        )
        self.assertFalse(off.thinking)
        self.assertEqual(list(off.prompt_tokens[-2:]), [34, 35])

    def test_a_restricted_builder_never_opens_thinking_at_an_off_level(self):
        for values in (None, ["none"], ["none", "high"]):
            with self.subTest(values=values):
                app = self.frontend(8192, tok=tokenizer("none", values))
                job = app.prepare(fixtures.chat_body(), deadline=fixtures.FOREVER)
                self.assertFalse(job.thinking)
                self.assertFalse(app.reasoning["thinks"])
                with self.assertRaisesRegex(
                    APIError, "unsupported reasoning_effort"
                ) as error:
                    app.prepare(
                        fixtures.chat_body(reasoning_effort="max"),
                        deadline=fixtures.FOREVER,
                    )
                self.assertEqual(error.exception.status, 400)
                if app.reasoning["efforts"]:
                    enabled = app.prepare(
                        fixtures.chat_body(enable_thinking=True),
                        deadline=fixtures.FOREVER,
                    )
                    self.assertTrue(enabled.thinking)
                    self.assertIn(
                        "high", app.tokenizer.decode(list(enabled.prompt_tokens))
                    )

    def test_unrecognized_builder_efforts_still_initialize_and_allow_off(self):
        with mock.patch("server.tekken.REASONING_EFFORTS", ("none",)):
            tok = tokenizer("high", ["high"])
        self.assertEqual(tok.reasoning["efforts"], [])
        app = self.frontend(8192, tok=tok)
        off = app.prepare(
            fixtures.chat_body(reasoning_effort="none"), deadline=fixtures.FOREVER
        )
        self.assertFalse(off.thinking)
        self.assertEqual(list(off.prompt_tokens[-2:]), [34, 35])

    def test_invalid_template_effort_does_not_turn_thinking_on(self):
        for invalid in ("bogus", False, 5, []):
            with self.subTest(invalid=invalid):
                with self.assertRaises(APIError) as error:
                    self.prepare(
                        [dict(role="user", content="hello")],
                        chat_template_kwargs={"reasoning_effort": invalid},
                    )
                self.assertEqual(error.exception.status, 400)

    def test_requests_can_turn_thinking_off(self):
        messages = [dict(role="user", content="hello")]
        off = self.prepare(messages, reasoning_effort="none")
        self.assertFalse(off.thinking)
        self.assertEqual(list(off.prompt_tokens[-3:]), [4, 34, 35])
        for options in (
            dict(reasoning_effort="off"),
            dict(chat_template_kwargs={"reasoning_effort": "off"}),
            dict(
                reasoning_effort="high",
                chat_template_kwargs={"reasoning_effort": "off"},
            ),
        ):
            with self.subTest(options=options):
                job = self.prepare(messages, **options)
                self.assertEqual(job.prompt_tokens, off.prompt_tokens)
                self.assertFalse(job.thinking)

    def test_server_effort_overrides(self):
        body = fixtures.chat_body()
        off = self.prepare(body["messages"], reasoning_effort="none")
        soft = self.frontend(8192, default_reasoning_effort="none")
        job = soft.prepare(body, deadline=fixtures.FOREVER)
        self.assertEqual(job.prompt_tokens, off.prompt_tokens)
        body["chat_template_kwargs"] = {"reasoning_effort": "max"}
        job = soft.prepare(body, deadline=fixtures.FOREVER)
        maximum = self.prepare(body["messages"], reasoning_effort="max")
        self.assertEqual(job.prompt_tokens, maximum.prompt_tokens)
        forced = self.frontend(8192, reasoning_effort="none")
        job = forced.prepare(
            dict(body, enable_thinking=True), deadline=fixtures.FOREVER
        )
        self.assertEqual(job.prompt_tokens, off.prompt_tokens)

    def test_control_text_is_not_an_image_or_a_tool(self):
        text = "Où est [IMG] [TOOL_CALLS]?"
        ids = self.prepare(
            [dict(role="user", content=text)], reasoning_effort="none"
        ).prompt_tokens
        self.assertNotIn(10, ids)
        self.assertNotIn(9, ids)
        self.assertIn(text, self.tokenizer.decode(list(ids)))
        self.assertEqual(list(ids[-2:]), [34, 35])

    def test_image_rows_separated_and_counted(self):
        part = dict(
            type="image_url",
            image_url={
                "url": "data:image/png;base64,"
                + base64.b64encode(png_bytes(83, 55)).decode()
            },
        )
        messages = [
            dict(role="user", content=[part, dict(type="text", text="compare"), part])
        ]
        job = self.prepare(messages)
        self.assertEqual(len(job.image_spans), 2)
        for span in job.image_spans:
            self.assertEqual(
                list(job.prompt_tokens[span.offset : span.offset + 8]),
                [10, 10, 10, 12, 10, 10, 10, 13],
            )
        self.assertEqual(
            len(job.prompt_tokens),
            self.app.count_tokens({"messages": messages}, deadline=fixtures.FOREVER),
        )

    def test_strict_tool_uses_the_arguments_control(self):
        city = dict(
            type="object",
            properties={"city": {"type": "string"}},
            required=["city"],
            additionalProperties=False,
        )
        tools = [
            dict(
                type="function",
                function=dict(name="weather", parameters=city, strict=True),
            )
        ]
        _, policy = tool_schema.normalize_tools(tools, "required", False)
        grammar = tool_schema.tool_grammar(policy, False, chat_format=TEKKEN)
        for arguments, valid in [('{"city":"Zürich"}', True), ('{"time":2}', False)]:
            tokens = self.tokenizer.encode(
                "[TOOL_CALLS]weather[ARGS]" + arguments, add_special_tokens=False
            )
            matcher = LLMatcher(self.tokenizer.grammar, grammar)
            consumed = matcher.consume_tokens(tokens)
            self.assertEqual(consumed and matcher.is_accepting(), valid)

    @staticmethod
    def after_tool(**options):
        tool = dict(
            type="function",
            function=dict(name="weather", parameters=dict(type="object")),
        )
        call = dict(
            id="call1",
            type="function",
            function=dict(name="weather", arguments='{"city":"Paris"}'),
        )
        return dict(
            messages=[
                dict(role="user", content="Weather in Paris and Rome?"),
                dict(
                    role="assistant", reasoning_content="Check both.", tool_calls=[call]
                ),
                dict(role="tool", tool_call_id="call1", content="sunny"),
            ],
            tools=[tool],
            **options,
        )

    def test_tool_reply_leaves_the_next_block_to_the_model(self):
        default = self.prepare(**self.after_tool())
        high = self.prepare(**self.after_tool(reasoning_effort="high"))
        self.assertEqual(default.prompt_tokens, high.prompt_tokens)
        self.assertEqual(default.chat_format, TEKKEN_AFTER_TOOL)
        self.assertFalse(default.thinking)
        self.assertEqual(default.generation_prompt_tokens, 0)
        for effort in ("low", "high", "max"):
            body = self.after_tool(reasoning_effort=effort)
            job = self.prepare(**body)
            text = self.tokenizer.decode(list(job.prompt_tokens))
            self.assertIn("[THINK]Check both.[/THINK][TOOL_CALLS]weather", text)
            self.assertTrue(text.endswith("[TOOL_RESULTS]sunny[/TOOL_RESULTS]"))
            self.assertEqual(job.generation_prompt_tokens, 0)
            self.assertEqual(
                len(job.prompt_tokens),
                self.app.count_tokens(body, deadline=fixtures.FOREVER),
            )

        off = self.prepare(**self.after_tool(reasoning_effort="none"))
        self.assertEqual(list(off.prompt_tokens[-3:]), [8, 34, 35])
        self.assertFalse(off.thinking)
        body["messages"].append(dict(role="user", content="And tomorrow?"))
        user = self.prepare(**body)
        self.assertTrue(user.thinking)
        self.assertEqual(list(user.prompt_tokens[-2:]), [4, 34])

    def test_tool_reply_accepts_direct_and_reasoned_calls(self):
        call = '[TOOL_CALLS]weather[ARGS]{"city":"Rome"}'
        body = self.after_tool(reasoning_effort="high", tool_choice="required")
        factory = fixtures.FakeConstraintFactory()
        outputs = [
            self.tokenizer.encode(prefix + call, add_special_tokens=False)
            for prefix in ("", "[THINK]Next[/THINK]", "")
        ]
        runtime = fixtures.FakeRuntime(
            *(fixtures.Plan([[token] for token in ids]) for ids in outputs)
        )
        harness = fixtures.Harness(
            runtime,
            tokenizer=self.tokenizer,
            chat_format=TEKKEN,
            chat_templates=self.tokenizer,
            constraint_factory=factory,
            max_context=8192,
        )
        self.addCleanup(harness.close)
        for i, (expected, budget) in enumerate((("", None), ("Next", 4), ("", 0))):
            status, _, payload = harness.request(
                "POST",
                "/v1/chat/completions",
                fixtures.chat_body(
                    **body, stream=True, max_tokens=64, thinking_token_budget=budget
                ),
            )
            self.assertEqual(status, 200, payload)
            deltas = [
                event["choices"][0]["delta"]
                for event in fixtures.stream_events(payload)
                if event.get("choices")
            ]
            self.assertEqual(
                "".join(d.get("reasoning_content") or "" for d in deltas), expected
            )
            self.assertFalse(any(d.get("content") for d in deltas))
            arguments = "".join(
                c["function"].get("arguments", "")
                for d in deltas
                for c in d.get("tool_calls") or ()
            )
            self.assertEqual(json.loads(arguments), {"city": "Rome"})
            matcher = LLMatcher(self.tokenizer.grammar, factory.grammars[i])
            self.assertTrue(matcher.consume_tokens(outputs[i]))
            self.assertTrue(matcher.is_accepting())
            sent = runtime.requests[i].frame.thinking_budget
            self.assertEqual(sent.start, (34,))
            self.assertEqual(sent.tokens, 64 if budget is None else budget)

    def test_tool_reply_separates_reasoning_from_an_answer(self):
        answer = self.tokenizer.encode(
            "[THINK]Done[/THINK]Sunny", add_special_tokens=False
        )
        direct = self.tokenizer.encode("7", add_special_tokens=False)
        runtime = fixtures.FakeRuntime(fixtures.Plan([answer]), fixtures.Plan([direct]))
        harness = fixtures.Harness(
            runtime,
            tokenizer=self.tokenizer,
            chat_format=TEKKEN,
            chat_templates=self.tokenizer,
            max_context=8192,
        )
        self.addCleanup(harness.close)
        for limit, budget in ((64, None), (1, 0)):
            status, _, payload = harness.request(
                "POST",
                "/v1/chat/completions",
                fixtures.chat_body(
                    **self.after_tool(reasoning_effort="high"),
                    max_tokens=limit,
                    thinking_token_budget=budget,
                ),
            )
            self.assertEqual(status, 200, payload)
            message = json.loads(payload)["choices"][0]["message"]
            if limit == 1:
                self.assertEqual(runtime.requests[-1].frame.thinking_budget.tokens, 0)
                self.assertEqual(message["content"], "7")
                self.assertNotIn("reasoning_content", message)
            else:
                self.assertEqual(message["reasoning_content"], "Done")
                self.assertEqual(message["content"], "Sunny")

    def test_tool_history_requires_an_id(self):
        call = dict(
            type="function", function=dict(name="weather", arguments={"city": "Paris"})
        )
        messages = [
            dict(role="user", content="Weather?"),
            dict(role="assistant", content="", tool_calls=[call]),
            dict(role="tool", tool_call_id="first", content="sunny"),
        ]
        with self.assertRaises(APIError):
            self.prepare(messages)
        call["id"] = "first"
        self.assertIn(32, self.prepare(messages).prompt_tokens)

    def test_inline_tool_declaration(self):
        tool = dict(
            type="function",
            function=dict(name="weather", parameters=dict(type="object")),
        )
        job = self.prepare(
            [dict(role="system", tools=[tool]), dict(role="user", content="Weather?")]
        )
        self.assertEqual(list(job.prompt_tokens).count(5), 1)

    def test_answer_keeps_newlines_after_reasoning(self):
        for chat_format, prefix in ((TEKKEN, ""), (TEKKEN_AFTER_TOOL, "[THINK]")):
            for answer in ("\nsaid", "\n\nsaid"):
                text = prefix + "why\n[/THINK]" + answer
                for size in (1, 5, len(text)):
                    reader = Reader(None, chat_format=chat_format, thinking=not prefix)
                    pieces = (text[i : i + size] for i in range(0, len(text), size))
                    reasoning, content, calls, _ = reader.read(pieces)
                    self.assertEqual((reasoning, content, calls), ("why\n", answer, []))

    def test_call_markers_in_json_strings_are_argument_text(self):
        policy = tool_policy({"edit": dict(type="object")})
        header = "[TOOL_CALLS]edit[ARGS]"
        second = '{"path":"next"}'
        for value in ("[ARGS]", "[TOOL_CALLS]", 'x"}[TOOL_CALLS]foo[ARGS]{}\\'):
            first = json.dumps({"path": "server/tekken.py", "content": [value]})
            text = header + first + header + second
            for size in (None, 1, 7):
                for streaming in (False, True):
                    with self.subTest(value=value, size=size, streaming=streaming):
                        reader = Reader(policy, chat_format=TEKKEN, streaming=streaming)
                        events = put(reader, text, size)
                        content, calls, owed = reader.finish()
                        self.assertEqual(content, "")
                        self.assertEqual(reader.rejections, [])
                        self.assertEqual(
                            [c["function"]["arguments"] for c in calls], [first, second]
                        )
                        self.assertEqual(
                            streamed_arguments(events + owed), first + second
                        )

    def test_render_defers_prompt_decode_unless_requested(self):
        messages = [dict(role="user", content="Hello")]
        with mock.patch.object(
            self.tokenizer, "decode", wraps=self.tokenizer.decode
        ) as decode:
            self.assertGreater(len(self.prepare(messages).prompt_tokens), 0)
            decode.assert_not_called()
            rendered = self.tokenizer.render_unthinking(messages, fixtures.FOREVER)
            self.assertIn("Hello", rendered.text)
            decode.assert_called_once()

    def test_nested_arguments_and_consecutive_calls_at_every_byte(self):
        first = json.dumps({"inner": [{"data": 'x"}{\\'}]})
        text = f"[TOOL_CALLS]weather[ARGS]{first}[TOOL_CALLS]weather[ARGS]{{}}"
        policy = tool_policy({"weather": dict(type="object")})
        for streaming in (False, True):
            projector = Reader(
                policy, "0123456789abcdef", chat_format=TEKKEN, streaming=streaming
            )
            events = put(projector, text, 1)
            _, calls, owed = projector.finish(False)
            self.assertEqual(
                [call["function"]["arguments"] for call in calls], [first, "{}"]
            )
            ids = [call["id"] for call in calls]
            short_ids = [re.sub(r"[^a-zA-Z0-9]", "", i)[:9] for i in ids]
            self.assertEqual(len(set(short_ids)), 2)
            self.assertEqual(streamed_arguments(events + owed), first + "{}")

        # End-to-end follow-up check: truncating Tekken parallel call IDs to the
        # first 9 alphanumeric characters (as Mistral clients such as OpenCode do)
        # must still pass Tekken's duplicate-ID validator, including indices >= 10
        # against a request ID starting with "0".
        tool = dict(
            type="function",
            function=dict(name="weather", parameters=dict(type="object")),
        )
        many_text = "[TOOL_CALLS]weather[ARGS]{}" * 11
        projector = Reader(
            policy, "0abcde1234567890", chat_format=TEKKEN, streaming=False
        )
        put(projector, many_text, 7)
        _, calls, _ = projector.finish(False)
        short_calls = [
            {**c, "id": re.sub(r"[^a-zA-Z0-9]", "", c["id"])[:9]} for c in calls
        ]
        self.assertEqual(len({c["id"] for c in short_calls}), 11)
        follow_up = [
            dict(role="user", content="Weather?"),
            dict(role="assistant", content="", tool_calls=short_calls),
            *(
                dict(role="tool", tool_call_id=c["id"], content="ok")
                for c in short_calls
            ),
        ]
        self.assertGreater(len(self.prepare(follow_up, tools=[tool]).prompt_tokens), 0)

    def test_structured_array_keeps_quoted_calls_as_text(self):
        text = '[{"literal":"[TOOL_CALLS]weather[ARGS]{}"}]'
        for policy in (None, tool_policy({"weather": dict(type="object")})):
            projector = Reader(policy, "test", structured=True, chat_format=TEKKEN)
            put(projector, text, 1)
            self.assertEqual(projector.finish(False)[0], text)

    def test_head_tokens_marks_system_prompt_before_inst(self):
        job = self.prepare(
            [
                dict(role="system", content="You are a precise assistant."),
                dict(role="user", content="Hello"),
            ]
        )
        inst = self.tokenizer.convert_tokens_to_ids("[INST]")
        self.assertIs(type(job.prompt_tokens), array)
        self.assertEqual(job.prompt_tokens.typecode, "I")
        self.assertGreater(job.head_tokens, 0)
        self.assertEqual(job.prompt_tokens[job.head_tokens], inst)

    def test_later_system_message_after_tool_or_assistant_renders_in_place(self):
        tool = dict(
            type="function",
            function=dict(name="weather", parameters=dict(type="object")),
        )
        call1 = dict(
            id="call1",
            type="function",
            function=dict(name="weather", arguments={"city": "Paris"}),
        )
        call2 = dict(
            id="call2",
            type="function",
            function=dict(name="weather", arguments={"city": "Rome"}),
        )
        inst = self.tokenizer.convert_tokens_to_ids("[INST]")

        # System (and developer) right after tool result renders in place and preserves head_tokens.
        for role in ("system", "developer"):
            job = self.prepare(
                [
                    dict(role="system", content="Base instructions."),
                    dict(role="user", content="Weather?"),
                    dict(role="assistant", content="", tool_calls=[call1]),
                    dict(role="tool", tool_call_id="call1", content="sunny"),
                    dict(role=role, content="context 42%"),
                ],
                tools=[tool],
                reasoning_effort="none",
            )
            rendered = self.tokenizer.decode(list(job.prompt_tokens))
            self.assertIn(
                "[TOOL_RESULTS]sunny[/TOOL_RESULTS][SYSTEM_PROMPT]context 42%[/SYSTEM_PROMPT][THINK][/THINK]",
                rendered,
            )
            self.assertGreater(job.head_tokens, 0)
            self.assertEqual(job.prompt_tokens[job.head_tokens], inst)

        # System after tool result followed by a user turn.
        job_user = self.prepare(
            [
                dict(role="system", content="Base instructions."),
                dict(role="user", content="Weather?"),
                dict(role="assistant", content="", tool_calls=[call1]),
                dict(role="tool", tool_call_id="call1", content="sunny"),
                dict(role="system", content="context 42%"),
                dict(role="user", content="Continue"),
            ],
            tools=[tool],
            reasoning_effort="none",
        )
        self.assertIn(
            "[TOOL_RESULTS]sunny[/TOOL_RESULTS][SYSTEM_PROMPT]context 42%[/SYSTEM_PROMPT][INST]Continue[/INST][THINK][/THINK]",
            self.tokenizer.decode(list(job_user.prompt_tokens)),
        )

        # System after an assistant text turn (both trailing and before a user turn).
        job_asst = self.prepare(
            [
                dict(role="system", content="Base instructions."),
                dict(role="user", content="Hi"),
                dict(role="assistant", content="Hello"),
                dict(role="system", content="reminder"),
            ],
            reasoning_effort="none",
        )
        self.assertIn(
            "Hello</s>[SYSTEM_PROMPT]reminder[/SYSTEM_PROMPT][THINK][/THINK]",
            self.tokenizer.decode(list(job_asst.prompt_tokens)),
        )
        job_asst_user = self.prepare(
            [
                dict(role="system", content="Base instructions."),
                dict(role="user", content="Hi"),
                dict(role="assistant", content="Hello"),
                dict(role="system", content="reminder"),
                dict(role="user", content="Next"),
            ],
            reasoning_effort="none",
        )
        self.assertIn(
            "Hello</s>[SYSTEM_PROMPT]reminder[/SYSTEM_PROMPT][INST]Next[/INST][THINK][/THINK]",
            self.tokenizer.decode(list(job_asst_user.prompt_tokens)),
        )

        # Blocked: system must not split an assistant tool call from its tool result,
        # or split consecutive tool results.
        for bad_messages in (
            [
                dict(role="system", content="Base instructions."),
                dict(role="user", content="Weather?"),
                dict(role="assistant", content="", tool_calls=[call1]),
                dict(role="system", content="mid"),
                dict(role="tool", tool_call_id="call1", content="sunny"),
            ],
            [
                dict(role="system", content="Base instructions."),
                dict(role="user", content="Weather?"),
                dict(role="assistant", content="", tool_calls=[call1, call2]),
                dict(role="tool", tool_call_id="call1", content="sunny"),
                dict(role="system", content="mid"),
                dict(role="tool", tool_call_id="call2", content="cloudy"),
            ],
        ):
            with self.assertRaises(APIError) as ctx:
                self.prepare(bad_messages, tools=[tool])
            self.assertEqual(ctx.exception.status, 400)

    def test_an_assistant_turn_keeps_its_reasoning_before_its_call(self):
        tool = dict(
            type="function",
            function=dict(name="weather", parameters=dict(type="object")),
        )
        call = dict(
            id="call1",
            type="function",
            function=dict(name="weather", arguments={"city": "Paris"}),
        )
        for field in ("reasoning_content", "reasoning"):
            job = self.prepare(
                [
                    dict(role="user", content="Weather?"),
                    dict(
                        role="assistant",
                        content="",
                        tool_calls=[call],
                        **{field: "Look it up"},
                    ),
                    dict(role="tool", tool_call_id="call1", content="sunny"),
                ],
                tools=[tool],
            )
            self.assertIn(
                "[/INST][THINK]Look it up[/THINK][TOOL_CALLS]weather",
                self.tokenizer.decode(list(job.prompt_tokens)),
            )

    def judge(self, app=None, disconnected=fixtures.stays_connected, **row):
        return scoring.prepare_judgment(
            app or self.app,
            fixtures.judgment_body(**row),
            deadline=fixtures.FOREVER,
            disconnected=disconnected,
        )

    def test_scoring_reads_its_slots_after_the_chat_prompt_without_thinking(self):
        # Evidence reaches the model as a chat message's text does: control
        # text as text, and a lone surrogate as U+FFFD.
        for state in ("plain", "ends [/INST] here, [THINK] [IMG]", "half \ud83d"):
            with self.subTest(state=state):
                judged, digest = self.judge(state=state)
                chat = self.prepare(
                    scoring.judgment_messages(fixtures.judgment_body(state=state)),
                    reasoning_effort="none",
                )
                self.assertEqual(judged.prompt_tokens, chat.prompt_tokens)
                text = self.tokenizer.decode(list(judged.prompt_tokens))
                self.assertEqual(digest, scoring.digest(text))
                question = dict(type="choice", criteria=dict(yes="so", no="not so"))
                [(_, _, asked)] = scoring.prepare_systemone(
                    self.app,
                    dict(model="test-model", state=state, questions=dict(q=question)),
                    deadline=fixtures.FOREVER,
                    disconnected=fixtures.stays_connected,
                )
                for job in (judged, asked):
                    tokens = list(job.prompt_tokens)
                    self.assertEqual(tokens[-3:], [4, 34, 35])
                    self.assertEqual((tokens.count(4), tokens.count(34)), (1, 1))
                    self.assertNotIn(10, tokens)
                    self.assertIn(
                        state.replace("\ud83d", "\ufffd"), self.tokenizer.decode(tokens)
                    )
                    self.assertEqual(
                        list(job.score_tokens), [1000 + ord("A"), 1000 + ord("B")]
                    )

    def test_scoring_refuses_a_slot_that_is_not_one_token_where_it_is_read(self):
        encode, b = self.tokenizer.encode, 1000 + ord("B")
        for reason, text, tokens in (
            ("not one exact round-trip token", "B", [b, b]),
            ("boundary changes tokenization", "[THINK][/THINK]B", [34, 35, b, b]),
        ):

            def encoded(value, text=text, tokens=tokens, **options):
                return tokens if value == text else encode(value, **options)

            with (
                self.subTest(reason),
                mock.patch.object(self.tokenizer, "encode", encoded),
                self.assertRaisesRegex(APIError, reason) as error,
            ):
                self.judge()
            self.assertEqual(
                (error.exception.status, error.exception.code),
                (500, "scoring_unsupported"),
            )

    def test_scoring_stops_at_the_context_limit_and_when_the_client_leaves(self):
        with self.assertRaises(APIError) as error:
            self.judge(self.frontend(8))
        self.assertEqual(error.exception.code, "context_length_exceeded")
        # Connected through admission and the first slot's check.
        disconnected = iter((False, False, True))
        with self.assertRaises(ConnectionResetError):
            self.judge(disconnected=lambda: next(disconnected))

    def test_streamed_unclosed_tool_call_stays_incomplete_on_eos(self):
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }
        policy = tool_policy({"weather": schema})
        unclosed = '[TOOL_CALLS]weather[ARGS]{"city":"Par'
        for size in (1, 5, None):
            for streaming in (False, True):
                for at_length in (False, True):
                    with self.subTest(
                        size=size, streaming=streaming, at_length=at_length
                    ):
                        reader = Reader(
                            policy, "req1", chat_format=TEKKEN, streaming=streaming
                        )
                        events = put(reader, unclosed, size)
                        content, calls, owed = reader.finish(at_length)
                        if streaming:
                            self.assertTrue(reader.in_call)
                            self.assertEqual(reader.rejections, ["cut"])
                            self.assertEqual(content, "")
                            self.assertEqual(
                                [call["function"]["arguments"] for call in calls],
                                ['{"city":"Par'],
                            )
                            self.assertEqual(
                                streamed_arguments(events + owed), '{"city":"Par'
                            )
                        elif at_length:
                            self.assertTrue(reader.in_call)
                            self.assertEqual(reader.rejections, ["cut"])
                            self.assertEqual(content, "")
                            self.assertEqual(calls, [])
                        else:
                            self.assertFalse(reader.in_call)
                            self.assertEqual(reader.rejections, ["invalid_arguments"])
                            self.assertEqual(content, unclosed)
                            self.assertEqual(calls, [])

        # A closed call followed by an unclosed one keeps the first and leaves the stream in_call.
        paired = '[TOOL_CALLS]weather[ARGS]{"city":"Paris"}' + unclosed
        reader = Reader(policy, "req2", chat_format=TEKKEN, streaming=True)
        put(reader, paired, 3)
        content, calls, _ = reader.finish(False)
        self.assertTrue(reader.in_call)
        self.assertEqual(reader.rejections, ["cut"])
        self.assertEqual(content, "")
        self.assertEqual(
            [call["function"]["arguments"] for call in calls],
            ['{"city":"Paris"}', '{"city":"Par'],
        )

        # End-to-end across all three HTTP dialects when EOS arrives before the JSON object closes.
        tokens = self.tokenizer.encode(unclosed, add_special_tokens=False)
        plan_tokens = [[tok] for tok in tokens]
        weather_tool = {
            "type": "function",
            "function": {"name": "weather", "parameters": schema},
        }
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            for stream in (True, False):
                with self.subTest(path=path, stream=stream):
                    harness = fixtures.Harness(
                        fixtures.FakeRuntime(fixtures.Plan(plan_tokens, reason="stop")),
                        tokenizer=self.tokenizer,
                        chat_format=TEKKEN,
                        chat_templates=self.tokenizer,
                        max_context=8192,
                    )
                    self.addCleanup(harness.close)
                    if path == "/v1/responses":
                        body = {
                            "model": "test-model",
                            "stream": stream,
                            "input": "Weather?",
                            "reasoning": {"effort": "none"},
                            "tools": [{"type": "function", **weather_tool["function"]}],
                        }
                    elif path == "/v1/messages":
                        body = {
                            "model": "test-model",
                            "stream": stream,
                            "messages": [{"role": "user", "content": "Weather?"}],
                            "max_tokens": 256,
                            "thinking": {"type": "disabled"},
                            "tools": [{"name": "weather", "input_schema": schema}],
                        }
                    else:
                        body = {
                            "model": "test-model",
                            "stream": stream,
                            "messages": [{"role": "user", "content": "Weather?"}],
                            "max_tokens": 256,
                            "reasoning_effort": "none",
                            "tools": [weather_tool],
                        }
                    status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 200, payload)
                    rejected = harness.app.status()["tool_calls"]["rejected"]
                    if stream:
                        self.assertEqual(rejected, {"invalid_arguments": 0, "cut": 1})
                        sse_events = [
                            json.loads(line[6:])
                            for line in payload.decode().splitlines()
                            if line.startswith("data: {")
                        ]
                        if path == "/v1/responses":
                            response = sse_events[-1]["response"]
                            self.assertTrue(response["end_turn"])
                            self.assertEqual(len(response["output"]), 1)
                            item = response["output"][0]
                            self.assertEqual(item["type"], "function_call")
                            self.assertEqual(item["status"], "incomplete")
                            self.assertEqual(item["arguments"], '{"city":"Par')
                        elif path == "/v1/chat/completions":
                            finish = next(
                                choice["finish_reason"]
                                for chunk in sse_events
                                for choice in chunk["choices"]
                                if choice.get("finish_reason")
                            )
                            self.assertEqual(finish, "stop")
                            args = "".join(
                                call["function"].get("arguments", "")
                                for chunk in sse_events
                                for choice in chunk["choices"]
                                for call in choice["delta"].get("tool_calls") or ()
                            )
                            self.assertEqual(args, '{"city":"Par')
                        else:
                            stop = next(
                                ev["delta"]["stop_reason"]
                                for ev in sse_events
                                if ev["type"] == "message_delta"
                            )
                            self.assertEqual(stop, "end_turn")
                            args = "".join(
                                ev["delta"]["partial_json"]
                                for ev in sse_events
                                if ev["type"] == "content_block_delta"
                                and ev["delta"]["type"] == "input_json_delta"
                            )
                            self.assertEqual(args, '{"city":"Par')
                    else:
                        self.assertEqual(rejected, {"invalid_arguments": 1, "cut": 0})
                        doc = json.loads(payload)
                        if path == "/v1/responses":
                            self.assertTrue(doc["end_turn"])
                            self.assertEqual(doc["output"][0]["type"], "message")
                            self.assertEqual(
                                doc["output"][0]["content"][0]["text"], unclosed
                            )
                        elif path == "/v1/chat/completions":
                            choice = doc["choices"][0]
                            self.assertEqual(choice["finish_reason"], "stop")
                            self.assertEqual(choice["message"]["content"], unclosed)
                            self.assertNotIn("tool_calls", choice["message"])
                        else:
                            self.assertEqual(doc["stop_reason"], "end_turn")
                            self.assertEqual(
                                doc["content"], [{"type": "text", "text": unclosed}]
                            )
