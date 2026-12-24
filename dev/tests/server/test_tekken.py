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
from mistral_common.protocol.instruct.request import ChatCompletionRequest

from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_images import png_bytes
from dev.tests.tool_output import (
    put,
    streamed_arguments,
    streamed_text,
    tool_policy,
)
from server import images, tool_schema
from server.chat_format import TEKKEN, TEKKEN_THINKING
from server.dialects import scoring
from server.errors import APIError
from server.output import (
    SPELLED_TAG_MARK,
    ReasoningSplitter,
    StreamingToolCallProjector,
)
from server.tekken import Tekken


def tokenizer():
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
                default="high",
                values=["low", "high", "max"],
            )
        },
    }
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
    def frontend(cls, max_context):
        return fixtures.make_frontend(
            cls.tokenizer,
            None,
            "test-model",
            max_context,
            fixtures.FOREVER,
            1,
            vision=True,
            chat_format=TEKKEN,
            chat_templates=cls.tokenizer,
            image_format=images.PIXTRAL_IMAGES,
        )

    def prepare(self, messages, **options):
        return self.app.prepare(
            dict(model="test-model", messages=messages, **options),
            deadline=fixtures.FOREVER,
        )

    def test_control_text_is_not_an_image_or_a_tool(self):
        text = "Où est [IMG] [TOOL_CALLS]?"
        ids = self.prepare([dict(role="user", content=text)]).prompt_tokens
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

    def test_a_user_turn_leaves_the_reasoning_s_opening_to_the_model(self):
        messages = [
            dict(role="system", content="Be brief."),
            dict(role="user", content="Weather in Paris?"),
        ]
        for effort in ("low", "high", "max"):
            job = self.prepare(messages, reasoning_effort=effort)
            reference = self.tokenizer.mistral.encode_chat_completion(
                ChatCompletionRequest.from_openai(messages, reasoning_effort=effort)
            ).tokens
            self.assertEqual(list(job.prompt_tokens), reference)
            self.assertEqual(job.prompt_tokens[-1], 4)
            self.assertEqual(job.chat_format.think_start_ids, (34,))
        off = self.prepare(messages, reasoning_effort="none")
        self.assertEqual(list(off.prompt_tokens[-3:]), [4, 34, 35])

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

    @staticmethod
    def called(name="weather", arguments="{}", call_id="call1"):
        function = dict(name=name, arguments=arguments)
        return dict(
            role="assistant",
            content="",
            tool_calls=[dict(id=call_id, type="function", function=function)],
        )

    def rendered(self, messages, **options):
        options.setdefault("reasoning_effort", "low")
        ids = self.prepare(messages, **options).prompt_tokens
        return self.tokenizer.decode(list(ids)).partition("[INST]")[2]

    def test_an_oddly_named_call_does_not_refuse_its_session(self):
        ask, more = dict(role="user", content="ask"), dict(role="user", content="more")
        answer = dict(role="tool", tool_call_id="call1", content="no such tool")
        for name in (
            "bash.run",
            "bash command",
            "functions:bash",
            "bash(ls)",
            "оболонка",
            "a" * 65,
            "[TOOL_CALLS]bash",
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    self.rendered([ask, self.called(name), answer, more]),
                    f"ask[/INST][TOOL_CALLS]{name}[ARGS]{{}}</s>"
                    "[TOOL_RESULTS]no such tool[/TOOL_RESULTS][INST]more[/INST]",
                )
        # A name that spells a control is text, not that control.
        ids = self.prepare([ask, self.called("[TOOL_CALLS]x"), answer]).prompt_tokens
        self.assertEqual(list(ids).count(9), 1)

    def test_a_broken_off_turn_does_not_refuse_its_session(self):
        ask, more = dict(role="user", content="ask"), dict(role="user", content="more")
        said = dict(role="assistant", content="said")
        result = dict(role="tool", tool_call_id="call1", content="ok")
        for messages, expected in (
            # The client stopped the call and has no result of it.
            (
                [ask, self.called(), more, said, more],
                "ask[/INST][TOOL_CALLS]weather[ARGS]{}</s>"
                "[INST]more[/INST]said</s>[INST]more[/INST]",
            ),
            # The client kept a result whose call it dropped.
            (
                [ask, said, result, more],
                "ask[/INST]said</s>[TOOL_RESULTS]ok[/TOOL_RESULTS][INST]more[/INST]",
            ),
            # The model ended its turn at once.
            (
                [ask, dict(role="assistant", content=""), more],
                "ask[/INST]</s>[INST]more[/INST]",
            ),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(self.rendered(messages), expected)

    def test_a_call_s_arguments_render_as_the_model_wrote_them(self):
        ask = dict(role="user", content="ask")
        result = dict(role="tool", tool_call_id="call1", content="ok")
        for sent, written in (
            ('{"a": "x", "b": [1, 2]}', None),
            # A client that parses the arguments writes them without spaces.
            ('{"a":"x","b":[1,2]}', '{"a": "x", "b": [1, 2]}'),
            ({"a": "x", "b": [1, 2]}, '{"a": "x", "b": [1, 2]}'),
            # The model's own layout, escapes and numbers.
            ('{\n  "a": "x"\n}', None),
            ('{"a": "\\u0456 \\/ x"}', None),
            ('{"a": 1.50, "a": 1e3}', None),
            # Broken ones, which a client may send back with their error.
            ('{"a": "x', None),
            ('{"a": "E:\\proj"}', None),
            ("ls -la", None),
            ("[1,2]", "[1, 2]"),
            ("", "{}"),
            (None, "{}"),
        ):
            with self.subTest(sent=sent):
                self.assertEqual(
                    self.rendered([ask, self.called(arguments=sent), result]),
                    f"ask[/INST][TOOL_CALLS]weather[ARGS]{written or sent}</s>"
                    "[TOOL_RESULTS]ok[/TOOL_RESULTS]",
                )

    def test_turns_without_reasoning_keep_the_block_their_prompt_wrote(self):
        off = dict(reasoning_effort="none")
        ask, more = dict(role="user", content="ask"), dict(role="user", content="more")
        result = dict(role="tool", tool_call_id="call1", content="ok")
        for turn, after, written in (
            (dict(role="assistant", content="said "), more, "said "),
            (self.called(), result, "[TOOL_CALLS]weather[ARGS]{}"),
            (dict(role="assistant", content=""), more, ""),
        ):
            with self.subTest(written=written):
                before = self.prepare([ask], **off).prompt_tokens
                ids = self.tokenizer.encode(written + "</s>", add_special_tokens=False)
                again = self.prepare([ask, turn, after], **off).prompt_tokens
                expected = [*before, *ids]
                self.assertEqual(list(again[: len(expected)]), expected)
        # A turn that reasoned keeps its own block alone.
        turn = dict(role="assistant", content="said", reasoning_content="why")
        self.assertEqual(
            self.rendered([ask, turn, more], **off),
            "ask[/INST][THINK]why[/THINK]said</s>[INST]more[/INST][THINK][/THINK]",
        )

    def test_newlines_after_the_reasoning_are_the_answer_s(self):
        # The template sets nothing between the two, so newlines there are
        # the model's, and a history without them parts from the cache.
        for text in ("[THINK]why\n[/THINK]\n\nsaid", "[THINK]why\n[/THINK]\nsaid"):
            for size in (1, 5, len(text)):
                with self.subTest(text=text, size=size):
                    splitter = ReasoningSplitter(False, True, TEKKEN_THINKING)
                    said = {"reasoning_content": "", "content": ""}
                    for at in range(0, len(text), size):
                        for kind, value in splitter.put(text[at : at + size]):
                            said[kind] += value
                    self.assertEqual(
                        "[THINK]{reasoning_content}[/THINK]{content}".format(**said),
                        text,
                    )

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

    def test_nested_arguments_and_consecutive_calls_at_every_byte(self):
        first = json.dumps({"inner": [{"data": 'x"}{\\'}]})
        text = f"[TOOL_CALLS]weather[ARGS]{first}[TOOL_CALLS]weather[ARGS]{{}}"
        policy = tool_policy({"weather": dict(type="object")})
        for streaming in (False, True):
            projector = StreamingToolCallProjector(
                policy, "0123456789abcdef", syntax=TEKKEN.call_syntax, streaming=streaming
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
        projector = StreamingToolCallProjector(
            policy, "0abcde1234567890", syntax=TEKKEN.call_syntax, streaming=False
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

    def read(self, text, size=None, incomplete=False, streaming=True):
        """What a client gets of the model's `text`: the content and each
        call's name and arguments, as it streams where `streaming`."""
        needs = dict(
            type="object",
            properties={"command": {"type": "string"}},
            required=["command"],
        )
        policy = tool_policy(
            {"bash": needs, "stock-data__load": needs, "deploy": dict(type="object")}
        )
        projector = StreamingToolCallProjector(
            policy, "0123", syntax=TEKKEN.call_syntax, streaming=streaming
        )
        events = put(projector, text, size)
        content, calls, owed = projector.finish(incomplete)
        events += owed
        returned = [
            (call["function"]["name"], call["function"]["arguments"]) for call in calls
        ]
        self.assertEqual(
            streamed_arguments(events), "".join(arguments for _, arguments in returned)
        )
        self.assertEqual(streamed_text(events), content)
        return content, returned, projector.rejections

    def check_calls(self, cases, **options):
        for text, content, calls, rejections in cases:
            for size in (None, 1, 7):
                for streaming in (False, True):
                    with self.subTest(text=text, size=size, streaming=streaming):
                        self.assertEqual(
                            self.read(text, size, streaming=streaming, **options),
                            (content, calls, rejections),
                        )

    def test_a_near_valid_call_is_read(self):
        ls, mark = '{"command": "ls"}', SPELLED_TAG_MARK
        self.check_calls(
            [
                # The name alone: a call without arguments.
                ("[TOOL_CALLS]bash", "", [("bash", "{}")], []),
                ("[TOOL_CALLS]bash[ARGS]", "", [("bash", "{}")], []),
                ("[TOOL_CALLS]deploy\n", "", [("deploy", "{}")], []),
                # [ARGS] left out, or spelled, before a whole object.
                (f"[TOOL_CALLS]bash{ls}", "", [("bash", ls)], []),
                (f"[TOOL_CALLS]bash {ls}", "", [("bash", ls)], []),
                (f"[TOOL_CALLS]bash[{mark}ARGS]{ls}", "", [("bash", ls)], []),
                (f"[TOOL_CALLS] Bash [ARGS] {ls}\n", "", [("bash", ls)], []),
                # Line breaks and tabs left as they are in a string.
                (
                    '[TOOL_CALLS]bash[ARGS]{"command": "cat <<E\n\tї\nE"}',
                    "",
                    [("bash", '{"command": "cat <<E\\n\\tї\\nE"}')],
                    [],
                ),
                # What a string quotes is the string's.
                (
                    f'[TOOL_CALLS]bash[ARGS]{{"command": "[{mark}ARGS]}}"}}',
                    "",
                    [("bash", f'{{"command": "[{mark}ARGS]}}"}}')],
                    [],
                ),
                # A name with a hyphen, and one the request does not declare.
                (
                    f"[TOOL_CALLS]stock-data__load[ARGS]{ls}",
                    "",
                    [("stock-data__load", ls)],
                    [],
                ),
                (f"[TOOL_CALLS]bash.run[ARGS]{ls}", "", [("bash.run", ls)], []),
                # Text before calls, and several of them.
                (
                    f"Look.[TOOL_CALLS]bash[ARGS]{ls}[TOOL_CALLS]bash",
                    "Look.",
                    [("bash", ls), ("bash", "{}")],
                    [],
                ),
            ]
        )

    def test_a_doubtful_call_is_refused_and_never_mended(self):
        refused = ["invalid_arguments"]
        for body in (
            # Its end is missing or in doubt.
            '{"command": "rm -rf /tmp/x',
            '{"command": "rm -rf /tmp/x"',
            '{"command": "ls"}}',
            '{"command": "ls"} and then',
            '{"command": "echo "}" > f"}',
            # A quote is missing, or stands unescaped in a string.
            '{"command": "ls -la, "timeout": 5}',
            '{"command": "python -c "print(1)"", "timeout": 5}',
            '{"command: "ls"}',
            # A lone backslash: E:\bin may mean a path or a control character.
            '{"command": "dir E:\\proj\\bin"}',
            # Not an object.
            "ls -la",
            '["ls"]',
            # A control token the model wrote inside its arguments.
            '{"command": "a[ARGS]b"}',
        ):
            text = "[TOOL_CALLS]bash[ARGS]" + body
            # A tool that needs arguments is returned without any, which its
            # client refuses; one that could run without them is not returned.
            runs = "[TOOL_CALLS]deploy[ARGS]" + body
            good = '[TOOL_CALLS]bash[ARGS]{"command": "ls"}'
            self.check_calls(
                [
                    (text, "", [("bash", "{}")], refused),
                    (runs, runs, [], refused),
                    # The calls beside it stay.
                    (
                        good + text + good,
                        "",
                        [
                            ("bash", '{"command": "ls"}'),
                            ("bash", "{}"),
                            ("bash", '{"command": "ls"}'),
                        ],
                        refused,
                    ),
                ]
            )
        self.check_calls(
            [
                # A call that opens inside another's arguments.
                (
                    '[TOOL_CALLS]bash[ARGS]{"command": "l[TOOL_CALLS]bash[ARGS]'
                    '{"command": "ls"}',
                    "",
                    [("bash", "{}"), ("bash", '{"command": "ls"}')],
                    refused,
                ),
                # No [ARGS], and no whole object after the name.
                ("[TOOL_CALLS]bash ls -la", "", [("bash", "{}")], refused),
                ('[TOOL_CALLS]bash{"command": "ls', "", [("bash", "{}")], refused),
                # No tool's name: text, as any opening that names none.
                ("[TOOL_CALLS]I will look", "[TOOL_CALLS]I will look", [], []),
                ("[TOOL_CALLS]", "[TOOL_CALLS]", [], []),
            ]
        )

    def test_a_cut_call_is_not_returned(self):
        whole = '[TOOL_CALLS]bash[ARGS]{"command": "ls"}'
        cut = [
            (whole[:end], "", [], ["cut"])
            for end in range(len("[TOOL_CALLS]"), len(whole))
        ]
        self.check_calls(cut, incomplete=True)
        self.check_calls(
            [(whole, "", [("bash", '{"command": "ls"}')], [])], incomplete=True
        )

    def test_structured_array_keeps_quoted_calls_as_text(self):
        text = '[{"literal":"[TOOL_CALLS]weather[ARGS]{}"}]'
        for policy, syntax in [
            (None, None),
            (tool_policy({"weather": dict(type="object")}), TEKKEN.call_syntax),
        ]:
            projector = StreamingToolCallProjector(
                policy, "test", structured=True, syntax=syntax
            )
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
            ]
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
            ]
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
