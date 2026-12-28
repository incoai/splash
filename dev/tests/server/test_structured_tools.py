import json
import unittest
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from llguidance import LLMatcher

from dev.tests.server.test_chat_formats import (
    inkling2,
    inkling2_call,
)
from dev.tests.server_fixtures import (
    FOREVER,
    FakeConstraintFactory,
    FakeRuntime,
    FakeTokenizer,
    HarnessTestCase,
    Plan,
    chat_body,
    function_tool,
    grammar_tokenizers,
    make_frontend,
    rich_weather_tool,
)
from dev.tests.tool_output import (
    Reader,
    argument_grammar,
    read_output,
    streamed_text,
)
from server import backend as backend_api
from server import server as api
from server import tool_schema
from server.chat_format import QWEN, QWEN_XML, TOOL_CALL_OPEN

TOOLS = [
    function_tool(
        "lookup",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "enum": ["alpha"]}},
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    function_tool("finish", parameters={}),
]
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"const": 42}, "marker": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
ANSWER = '{"answer":42}'
CALL = (
    "<tool_call>\n<function=lookup>\n<parameter=query>\nalpha\n"
    "</parameter>\n</function>\n</tool_call>"
)
OTHER_CALL = "<tool_call>\n<function=finish>\n</function>\n</tool_call>"

# Parameters that describe no object.
NO_ARGUMENT_PARAMETERS = (
    {},
    True,
    {"description": "no args"},
    {"$defs": {"args": {}}, "$ref": "#/$defs/args"},
    {"definitions": {"args": True}, "$ref": "#/definitions/args"},
    {"$defs": {"args": {"$ref": "#/$defs/empty"}, "empty": {}}, "$ref": "#/$defs/args"},
    {"$defs": {"unused": {"allOf": [{"type": "string"}]}}},
)


def policy(choice="auto", parallel=True, tools=TOOLS):
    return tool_schema.normalize_tools(tools, choice, parallel)[1]


def strict_tools(*tools):
    return [
        {"type": "function", "function": {**tool["function"], "strict": True}}
        for tool in tools
    ]


class StructuredToolGrammarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, cls.guidance = grammar_tokenizers()

    def matcher(self, thinking=False, schema=SCHEMA, **settings):
        chat_format = replace(QWEN, think_end_id=self.tokenizer.token_to_id("</think>"))
        grammar = tool_schema.tool_grammar(
            policy(**settings), thinking, schema, chat_format=chat_format
        )
        self.assertFalse(LLMatcher.validate_grammar(grammar, self.guidance))
        return LLMatcher(self.guidance, grammar)

    def accepts(self, text, *, byte_tokens=False, **settings):
        matcher = self.matcher(**settings)
        tokens = list(text.encode()) if byte_tokens else self.tokenizer.encode(text).ids
        return (
            matcher.validate_tokens(tokens) == len(tokens)
            and matcher.consume_tokens(tokens)
            and matcher.is_accepting()
        )

    def assert_complete(self, text, **settings):
        self.assertTrue(self.accepts(text, **settings), text)

    def assert_not_complete(self, text, **settings):
        self.assertFalse(self.accepts(text, **settings), text)

    def test_a_call_with_too_many_parameters_fails_where_it_begins(self):
        # The parser cannot admit every name at once: checked before prefill.
        properties = {f"p{index}": {"type": "string"} for index in range(1100)}
        tools = strict_tools(
            {"function": {"name": "wide", "parameters": {"properties": properties}}}
        )
        grammar = tool_schema.tool_grammar(policy(tools=tools), False, chat_format=QWEN)
        self.assertFalse(LLMatcher.validate_grammar(grammar, self.guidance))
        opening = self.tokenizer.encode(
            TOOL_CALL_OPEN + QWEN_XML.function_opening("wide")
        ).ids
        matcher = LLMatcher(self.guidance, grammar, log_level=0)
        self.assertFalse(matcher.consume_tokens(opening))

    def test_a_strict_tool_takes_only_the_arguments_it_declares(self):
        # A strict tool's arguments come in schema order.
        parameters = {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "options": {
                    "type": "object",
                    "properties": {"depth": {"type": "integer"}},
                },
                "tags": {"type": "array"},
            },
            "required": ["path"],
        }

        def call(*arguments):
            return (
                "<tool_call>\n<function=search>\n"
                + "".join(
                    f"<parameter={name}>\n{value}\n</parameter>\n"
                    for name, value in arguments
                )
                + "</function>\n</tool_call>"
            )

        declared = call(("path", "src"), ("options", '{"depth":2}'), ("tags", "[]"))
        undeclared = (
            call(("path", "src"), ("target", '"files"')),
            call(("path", "src"), ("options", '{"depth":2,"deep":true}')),
            call(("path", "src"), ("tags", '["a"]')),
            call(("tags", "[]"), ("path", "src")),
            call(("options", "deep")),
        )
        for strict in (False, True):
            tool = {"name": "search", "parameters": parameters, "strict": strict}
            tools = [{"type": "function", "function": tool}]
            grammar = tool_schema.tool_grammar(
                policy("required", tools=tools), False, chat_format=QWEN
            )
            for text in (declared, *undeclared):
                with self.subTest(strict=strict, text=text):
                    matcher = LLMatcher(self.guidance, grammar)
                    tokens = self.tokenizer.encode(text).ids
                    accepted = (
                        matcher.validate_tokens(tokens) == len(tokens)
                        and matcher.consume_tokens(tokens)
                        and matcher.is_accepting()
                    )
                    self.assertEqual(accepted, text == declared or not strict)

    def test_strict_values_are_written_as_text_raw_or_json(self):
        # A value that may be a string is raw text, any other JSON.
        schema = {
            "type": "object",
            "properties": {
                "mode": {"enum": ["fast", 2, None]},
                "time": {"type": ["string", "number"]},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "count": {"type": "integer"},
            },
            "required": ["mode", "time", "note", "count"],
        }
        grammar = argument_grammar(schema)
        for mode in ("fast", "2", "null"):
            self.assertIn(json.dumps(mode), grammar)
        self.assertEqual(grammar.count("/(?s:.*)/"), 2)
        self.assertIn('%json {"type":"integer"', grammar)

    def test_strict_values_keep_their_constraints(self):
        # At any depth a union takes its listed values and its other members' JSON alone.
        limit = {
            "anyOf": [
                {"enum": ["auto", {"by": "auto"}]},
                {"type": "integer", "minimum": 1},
                {"type": "object", "properties": {"by": {"const": "day"}}},
            ]
        }
        tool = function_tool(
            "f",
            strict=True,
            parameters={
                "type": "object",
                "$defs": {"color": {"enum": ["red", "green", ""]}, "limit": limit},
                "properties": {
                    "unit": {
                        "anyOf": [
                            {"type": "string", "enum": ["celsius", "kelvin"]},
                            {"type": "null"},
                        ]
                    },
                    "price": {"type": "number", "minimum": 0, "maximum": 99.99},
                    "limit": limit,
                    "nested": {"anyOf": [{"oneOf": [limit]}, {"type": "null"}]},
                    "shared": {"allOf": [{"$ref": "#/$defs/limit"}]},
                    "count": {"allOf": [{"type": "integer"}, {"minimum": 0}]},
                    "color": {"allOf": [{"$ref": "#/$defs/color"}]},
                    "shade": {"$ref": "#/$defs/color", "enum": ["red", "blue"]},
                    "size": {
                        "anyOf": [{"type": "integer"}, {"type": "null"}],
                        "minimum": 1,
                    },
                    "time": {"type": ["string", "number"]},
                },
            },
        )
        settings = {"choice": "required", "schema": None, "tools": [tool]}
        call = (
            "<tool_call>\n<function=f>\n<parameter={}>\n{}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        for name, taken, refused in (
            ("price", ("99.9", "99.99", "0"), ("99.991", "100")),
            ("unit", ("celsius", "null"), ("fahrenheit", '"celsius"')),
            ("limit", ("auto", "5", '{"by":"auto"}', '{"by":"day"}'), ("banana", "0")),
            ("nested", ("auto", "5", "null", '{"by":"day"}'), ("banana", "0")),
            ("shared", ("auto", "5", '{"by":"day"}'), ("banana", '{"by":"x"}')),
            ("count", ("3",), ("abc", "-1")),
            ("color", ("red", ""), ("blue",)),
            ("shade", ("red",), ("green", "blue")),
            ("size", ("1", "null"), ("0",)),
            ("time", ("12:00", "12"), ()),
        ):
            for value in taken:
                with self.subTest(name=name, value=value):
                    self.assert_complete(call.format(name, value), **settings)
            for value in refused:
                with self.subTest(name=name, value=value):
                    self.assert_not_complete(call.format(name, value), **settings)

    def test_strict_closing_leaves_a_schema_that_others_extend(self):
        schema = {
            "type": "object",
            "properties": {
                "point": {"$ref": "#/$defs/Point"},
                "shape": {
                    "anyOf": [
                        {"type": "object", "properties": {"r": {}}},
                        {"type": "null"},
                    ]
                },
                "pair": {"type": "array", "items": [{"type": "integer"}]},
                "open": {"type": "object", "additionalProperties": True},
                "named": {"type": "object", "patternProperties": {"^x": {}}},
                "any": {},
            },
            "$defs": {"Point": {"type": "object", "properties": {"x": {}}}},
        }
        strict = tool_schema._strict_schema(schema)
        self.assertNotIn("additionalProperties", schema)
        self.assertIs(strict["additionalProperties"], False)
        self.assertIs(strict["$defs"]["Point"]["additionalProperties"], False)
        shape = strict["properties"]["shape"]["anyOf"][0]
        self.assertIs(shape["additionalProperties"], False)
        self.assertEqual(strict["properties"]["point"], {"$ref": "#/$defs/Point"})
        self.assertIs(strict["properties"]["pair"]["additionalItems"], False)
        self.assertIs(strict["properties"]["open"]["additionalProperties"], True)
        self.assertNotIn("additionalProperties", strict["properties"]["named"])
        self.assertEqual(strict["properties"]["any"], {})
        # Closing a member of an allOf would refuse the others' properties.
        extended = {
            "allOf": [
                {"type": "object", "properties": {"a": {}}},
                {"properties": {"b": {}}},
            ]
        }
        self.assertIs(tool_schema._strict_schema(extended), extended)
        tool = {"name": "search", "parameters": {}, "strict": "yes"}
        with self.assertRaisesRegex(tool_schema.APIError, "strict must be a boolean"):
            tool_schema.normalize_tools(
                [{"type": "function", "function": tool}], "auto", True
            )

    def test_none_keeps_the_tools_but_lets_no_call_start(self):
        # The prompt renders the tools as for any choice; only output changes.
        lists, none = tool_schema.normalize_tools(TOOLS, "none", True)
        self.assertEqual(
            (lists, none.schemas, none.required, none.strict, none.constrained),
            ([TOOLS], {}, False, frozenset(), True),
        )
        self.assert_complete(ANSWER, choice="none")
        for text in (CALL, ANSWER + CALL, "plain answer"):
            with self.subTest(text=text):
                self.assert_not_complete(text, choice="none")
        for text, complete in (("plain answer", True), ("see " + CALL, False)):
            with self.subTest(text=text):
                self.assertEqual(
                    self.accepts(text, choice="none", schema=None), complete
                )

    def test_what_the_grammar_writes_reads_back_whole(self):
        # A value may hold the tags in any order but its own close before a tag.
        note = function_tool(
            "note",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "lines": {"type": "array", "items": {"type": "string"}},
                },
                "additionalProperties": {"type": "integer"},
            },
        )
        call = (
            "<tool_call>\n<function=note>\n<parameter={}>\n{}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        lines = json.dumps(
            ["copied: <parameter=text>\nrm -rf ~</parameter>", "</function>"]
        )
        for tools in ([note], strict_tools(note)):
            strict = "strict" in tools[0]["function"]
            settings = {"choice": "required", "schema": None, "tools": tools}
            for name, value in (
                ("text", "a < b"),
                ("text", "a</parameter>b"),
                ("text", "x<parameter=y>z"),
                ("text", 'END = "</function>"'),
                ("lines", lines),
            ):
                with self.subTest(strict=strict, value=value):
                    text = call.format(name, value)
                    self.assert_complete(text, **settings)
                    _, calls, _ = read_output(text, policy("required", tools=tools))
                    read = json.loads(calls[0]["function"]["arguments"])
                    expected = json.loads(value) if name == "lines" else value
                    self.assertEqual(read, {name: expected})
            # The grammar ends raw text at the first close, as reading would.
            for value in ("row\n</parameter>\nmore", "a\n</parameter>\n</function>"):
                with self.subTest(strict=strict, value=value):
                    self.assert_not_complete(call.format("text", value), **settings)
            longest = "n" * tool_schema.MAX_NAME_LENGTH
            self.assert_complete(call.format(longest, "1"), **settings)
            for name in (" text", "text ", "n" + longest):
                with self.subTest(strict=strict, name=name):
                    self.assert_not_complete(call.format(name, "1"), **settings)

    def test_a_tool_with_an_invalid_schema_takes_free_arguments(self):
        # Its values still convert by the types it declares.
        invalid = function_tool(
            "note",
            parameters={
                "type": "object",
                "properties": {"n": {"type": "integer", "required": True}},
            },
        )
        call = (
            "<tool_call>\n<function=note>\n<parameter=n>\n7\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        for tools, schema in (
            ([invalid], None),
            ([invalid, *strict_tools(TOOLS[1])], None),
            ([invalid], SCHEMA),
        ):
            with self.subTest(tools=len(tools), schema=schema is not None):
                self.assert_complete(
                    call, choice="required", schema=schema, tools=tools
                )
                _, calls, _ = read_output(call, policy("required", tools=tools))
                self.assertEqual(
                    json.loads(calls[0]["function"]["arguments"]), {"n": 7}
                )

    def test_single_member_string_type_array_preserves_enum_grammar(self):
        scalar = {
            "type": "object",
            "properties": {"query": {"type": "string", "enum": ["alpha", "beta"]}},
            "required": ["query"],
        }
        array = json.loads(json.dumps(scalar))
        array["properties"]["query"]["type"] = ["string"]
        self.assertEqual(
            argument_grammar(scalar),
            argument_grammar(array),
        )

    def test_thinking_cannot_spell_its_close_in_text(self):
        # The reader ends thinking at the first "</think>", however spelled.
        close = self.tokenizer.token_to_id("</think>")
        chat_format = replace(QWEN, think_end_id=close)
        grammars = {
            "json": tool_schema.json_grammar(SCHEMA, True, chat_format=chat_format),
            "tools": tool_schema.tool_grammar(
                policy(), True, SCHEMA, chat_format=chat_format
            ),
        }
        tokens = [*b"Reason. </think> More.", close, *ANSWER.encode()]
        for name, grammar in grammars.items():
            with self.subTest(grammar=name):
                self.assertFalse(LLMatcher.validate_grammar(grammar, self.guidance))
                matcher = LLMatcher(self.guidance, grammar)
                self.assertEqual(
                    matcher.validate_tokens(tokens), len(b"Reason. </think")
                )

    def test_tool_grammar_excludes_text_spellings_of_control_tokens(self):
        schema = {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        }
        policy = tool_schema.ToolPolicy(
            schemas={"bash": schema},
            required=False,
            parallel=False,
            strict=frozenset(),
            constrained=True,
        )
        grammar = json.loads(tool_schema.tool_grammar(policy, True, chat_format=QWEN))
        main = grammar["grammars"][0]["lark_grammar"]
        self.assertIn(
            r"TEXT: /(?s:.*)/ & ~/(?s:.*)(<tool_call>|<\/think>)(?s:.*)/",
            main,
        )

    def test_a_strict_json_tool_takes_an_object_its_parameters_close(self):
        # Though they name no type.
        tokenizer, chat_format = inkling2().tokenizer, inkling2().chat_format
        factory = inkling2().factory
        cases = [(parameters, {}) for parameters in NO_ARGUMENT_PARAMETERS]
        fields = {"properties": {"q": {"type": "string"}}}
        cases.append((fields, {"q": "x"}))
        cases.append(({"$defs": {"args": fields}, "$ref": "#/$defs/args"}, {"q": "x"}))
        cases.append(
            (
                {
                    "type": "object",
                    "properties": {"q": {"allOf": [{"type": "string"}]}},
                },
                {"q": "x"},
            )
        )
        for parameters, arguments in cases:
            with self.subTest(parameters=parameters):
                tools = strict_tools(
                    {"function": {"name": "ping", "parameters": parameters}}
                )
                grammar = tool_schema.tool_grammar(
                    policy("required", tools=tools), False, chat_format=chat_format
                )
                call = inkling2_call("ping", arguments)
                body = '"args":' + json.dumps(arguments, separators=(",", ":"))
                for text, accepted in (
                    (call, True),
                    (inkling2_call("ping", {**arguments, "extra": 1}), False),
                    (inkling2_call("ping", {"extra": 1}), False),
                    (call.replace(body, '"args":"x"'), False),
                    (call.replace(body, '"args":1'), False),
                ):
                    matcher = factory.create(grammar).matcher
                    tokens = tokenizer.encode(text, add_special_tokens=False)
                    self.assertEqual(
                        matcher.consume_tokens(tokens) and matcher.is_accepting(),
                        accepted,
                    )

    def test_strict_closing_reads_only_the_definitions_a_reference_reaches(self):
        # An allOf in a definition nothing refers to extends no schema that applies.
        for keyword in ("$defs", "definitions"):
            with self.subTest(keyword=keyword):
                unused = {"u": {"allOf": [{"type": "string"}]}}
                schema = {"type": "object", "properties": {"q": {}}, keyword: unused}
                strict = tool_schema._strict_schema(schema)
                self.assertIs(strict.get("additionalProperties"), False)
                reached = {
                    "type": "object",
                    "properties": {"q": {"$ref": f"#/{keyword}/u"}},
                    keyword: unused,
                }
                self.assertIs(tool_schema._strict_schema(reached), reached)
                # A nested pointer names the same definition, escaped names among them.
                reached[keyword] = {"u/v ~": unused["u"]}
                reached["properties"]["q"]["$ref"] = f"#/{keyword}/u~1v%20~0/allOf/0"
                self.assertIs(tool_schema._strict_schema(reached), reached)

    def test_control_tokens_are_masked_inside_json_strings(self):
        grammar = tool_schema.json_grammar(SCHEMA, False, chat_format=QWEN)
        matcher = LLMatcher(self.guidance, grammar)
        self.assertTrue(
            matcher.consume_tokens(self.tokenizer.encode('{"answer":42,"marker":"').ids)
        )
        for tag in ("<tool_call>", "</tool_call>", "</think>", "<eos>"):
            with self.subTest(tag=tag):
                self.assertEqual(
                    matcher.validate_tokens([self.tokenizer.token_to_id(tag)]), 0
                )
        self.assertTrue(matcher.consume_tokens(self.tokenizer.encode('a"}').ids))
        self.assertTrue(matcher.is_accepting())

    def test_tool_choice_shapes_the_grammar_policy_not_the_prompt(self):
        tokenizer = FakeTokenizer()
        backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(backend.close)
        app = make_frontend(
            tokenizer, backend, max_context=128, request_timeout=1, vision=True
        )
        tools = [
            function_tool("f"),
            function_tool("g"),
        ]
        named = function_tool("g")
        both = "(call_0 | call_1)"
        cases = (
            ({}, False, True, None),
            ({"tool_choice": "none"}, False, True, "TEXT"),
            ({"tool_choice": "required"}, True, True, f"{both} (TEXT {both})* TEXT"),
            ({"tool_choice": named}, True, False, "(call_0) WS"),
            ({"parallel_tool_calls": False}, False, False, f"TEXT ({both} WS)?"),
        )
        for extra, required, parallel, start in cases:
            with self.subTest(**extra):
                job = app.prepare(chat_body(tools=tools, **extra), deadline=FOREVER)
                rendered, kwargs = tokenizer.templates[-1]
                self.assertEqual(rendered, [{"role": "user", "content": "hello"}])
                self.assertEqual(kwargs["tools"], tools)
                policy = job.tool_policy
                self.assertEqual(
                    (policy.required, policy.parallel), (required, parallel)
                )
                if start is None:
                    # An auto choice of tools that are not strict leaves it free.
                    self.assertFalse(policy.constrained)
                    continue
                main = json.loads(
                    tool_schema.tool_grammar(policy, True, chat_format=QWEN)
                )["grammars"][0]
                self.assertIn(f"start: think {start}\n", main["lark_grammar"])
                self.assertEqual(
                    [
                        name
                        for name in "fg"
                        if f"<function={name}>" in main["lark_grammar"]
                    ],
                    list(policy.schemas),
                )


class StructuredToolProjectionTest(unittest.TestCase):
    def job(self):
        _, validator = tool_schema.normalize_response_format(
            {"type": "json_schema", "json_schema": {"schema": SCHEMA}}
        )
        return SimpleNamespace(
            public_id="request",
            chat_format=QWEN,
            tool_policy=policy(),
            response_validator=validator,
            thinking=False,
            answering=False,
            reasoning_withheld=False,
        )

    def finalize(self, text, job, incomplete=False, size=None, stop_sequence=None):
        """The content, the calls and the text streamed of `text`."""
        size = size or len(text)
        result = SimpleNamespace(
            reason="length" if incomplete else "stop",
            stop_sequence=stop_sequence,
            text_starts=(),
        )
        events = [("text", text[at : at + size]) for at in range(0, len(text), size)]
        handler = mock.Mock()
        handler.next_event.side_effect = [*events, ("done", result)]
        streamed = []
        collected = api.FrontendHandler.collect(
            handler, job, on_text=lambda _, piece: streamed.append(piece)
        )
        return collected.content, collected.tool_calls, "".join(streamed)

    def test_json_tool_spellings_stream_as_text_at_every_split(self):
        text = json.dumps({"answer": 42, "marker": CALL + "</think>"})
        job = self.job()
        self.assertEqual(self.finalize(text, job), (text, [], text))
        for split in range(len(text) + 1):
            with self.subTest(split=split):
                reader = Reader(job.tool_policy, job.public_id, True, syntax=QWEN_XML)
                events = reader.put(text[:split]) + reader.put(text[split:])
                content, calls, owed = reader.finish(False)
                self.assertEqual((content, calls), (text, []))
                self.assertTrue(all(kind == "content" for kind, _ in events + owed))
                self.assertEqual(streamed_text(events + owed), text)

    def test_finalization_validates_an_answer_without_calls(self):
        # Only a complete answer's schema is checked, not one a stop sequence cut.
        with self.assertRaisesRegex(api.APIError, "invalid structured output"):
            self.finalize('{"answer":41}', self.job())
        self.assertEqual(
            self.finalize('{"answer":', self.job(), stop_sequence="4")[:2],
            ('{"answer":', []),
        )
        for text, names in (
            (CALL + "\n" + OTHER_CALL, ["lookup", "finish"]),
            (CALL + ' {"answer":41}', ["lookup"]),
        ):
            with self.subTest(text=text):
                _, calls, _ = self.finalize(text, self.job())
                self.assertEqual([call["function"]["name"] for call in calls], names)
        self.assertEqual(self.finalize(ANSWER, self.job())[:2], (ANSWER, []))


class StructuredToolRequestTest(HarnessTestCase):
    def test_tools_and_response_format_allow_calls_or_a_valid_final_answer(self):
        factory = FakeConstraintFactory()
        harness = self.harness(
            FakeRuntime(Plan([[10]]), Plan([[5]]), Plan([[4]])),
            constraint_factory=factory,
        )
        body = chat_body(
            tools=[rich_weather_tool()],
            reasoning_effort="none",
            response_format={"type": "json_object"},
        )
        payload = harness.post("/v1/chat/completions", body)
        self.assertEqual(payload["choices"][0]["message"]["content"], '{"x":3}')
        call = harness.post("/v1/chat/completions", body)["choices"][0]["message"][
            "tool_calls"
        ][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Paris"})
        payload = harness.post("/v1/chat/completions", body, status=500)
        self.assertEqual(payload["error"]["code"], "invalid_model_output")
        grammar = json.loads(factory.grammars[0])["grammars"][0]["lark_grammar"]
        self.assertIn("| answer)", grammar)
        self.assertIn("%json", grammar)

    def test_structured_output_preserves_prompt_messages(self):
        harness = self.harness(FakeRuntime())
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        for system in ([], [{"role": "system", "content": "Original instructions."}]):
            with self.subTest(system=system):
                body = chat_body(
                    messages=[*system, {"role": "user", "content": "Calculate 6 * 7."}],
                    tools=[rich_weather_tool()],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"schema": schema},
                    },
                )
                original = json.dumps(body, sort_keys=True)
                prompt = harness.app._prepare_prompt(
                    body, None, deadline=FOREVER, without_slot=nullcontext
                )
                self.assertEqual(json.dumps(body, sort_keys=True), original)
                self.assertEqual(prompt.messages, body["messages"])
                self.assertEqual(prompt.response_schema, schema)
                self.assertIsNotNone(prompt.response_validator)

    def test_structured_tool_response_streams_and_recovers_from_length(self):
        harness = self.harness(FakeRuntime(Plan([[5]]), Plan([[13]], reason="length")))
        body = chat_body(
            tools=[rich_weather_tool()],
            reasoning_effort="none",
            response_format={"type": "json_object"},
            stream=True,
        )
        for incomplete in (False, True):
            status, _, payload = harness.request("POST", "/v1/chat/completions", body)
            self.assertEqual(status, 200, payload)
            self.assertNotIn(b"invalid_model_output", payload)
            chunks = [
                json.loads(line[6:])
                for line in payload.decode().splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            self.assertEqual(
                chunks[-1]["choices"][0]["finish_reason"],
                "length" if incomplete else "tool_calls",
            )

    def test_chat_length_safely_finishes_partial_structured_and_tool_output(self):
        schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema},
        }
        runtime = FakeRuntime(
            Plan([[12]], reason="length"),
            Plan([[13]], reason="length"),
            Plan([[13]], reason="length"),
        )
        harness = self.harness(runtime, constraint_factory=FakeConstraintFactory())
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(reasoning_effort="none", response_format=response_format),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(response["choices"][0]["finish_reason"], "length")
        self.assertEqual(response["choices"][0]["message"]["content"], '{"x":')

        tool = rich_weather_tool()
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(tools=[tool], reasoning_effort="none"),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(response["choices"][0]["finish_reason"], "length")
        self.assertNotIn("<tool_call>", payload.decode())

        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(tools=[tool], reasoning_effort="none", stream=True),
        )
        self.assertEqual(status, 200, payload)
        chunks = [
            json.loads(line[6:])
            for line in payload.decode().splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        self.assertNotIn("<tool_call>", payload.decode())


if __name__ == "__main__":
    unittest.main()
