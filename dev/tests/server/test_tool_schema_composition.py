import copy
import json
import unittest
from unittest import mock

from llguidance import LLMatcher

from dev.tests.server import test_partial_tool_output as partial
from dev.tests.server_fixtures import (
    FakeConstraintFactory,
    FakeRuntime,
    HarnessTestCase,
    chat_body,
    function_tool,
    grammar_tokenizers,
    no_signed_thinking,
)
from dev.tests.tool_output import (
    argument_grammar,
    read_output,
    streamed_arguments,
    tool_policy,
)
from server import tool_schema
from server.chat_format import QWEN
from server.dialects import anthropic as anthropic_dialect
from server.dialects import responses as responses_dialect
from server.errors import APIError
from server.tool_schema import _grammar_compatible_schema


def strict_policy(*schemas):
    tools = [
        function_tool(f"t{index}", parameters=schema, strict=True)
        for index, schema in enumerate(schemas)
    ]
    return tool_schema.normalize_tools(tools, "required", False)[1]


class ToolSchemaCompositionTests(HarnessTestCase):
    """A strict tool's arguments, as its grammar and its reader take them."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer, cls.guidance = grammar_tokenizers()

    def accepts(self, policy, xml):
        matcher = LLMatcher(
            self.guidance, tool_schema.tool_grammar(policy, False, chat_format=QWEN)
        )
        tokens = self.tokenizer.encode(xml).ids
        return (
            matcher.validate_tokens(tokens) == len(tokens)
            and matcher.consume_tokens(tokens)
            and matcher.is_accepting()
        )

    def check_arguments(self, schema, arguments, expected=None):
        """The grammar takes `arguments`, which read back as `expected`."""
        original = copy.deepcopy(schema)
        policy = strict_policy(schema)
        self.assertFalse(
            LLMatcher.validate_grammar(
                tool_schema.tool_grammar(policy, False, chat_format=QWEN), self.guidance
            )
        )
        shape = policy.argument_schemas["t0"]
        names = [name for name in shape["properties"] if name in arguments]
        names += [name for name in arguments if name not in shape["properties"]]
        xml = "<tool_call>\n<function=t0>\n"
        for name in names:
            value = arguments[name]
            encoded = value if isinstance(value, str) else json.dumps(value)
            xml += f"<parameter={name}>\n{encoded}\n</parameter>\n"
        xml += "</function>\n</tool_call>"
        self.assertTrue(self.accepts(policy, xml), xml)
        _, calls, events = read_output(xml, policy, size=1)
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            arguments if expected is None else expected,
        )
        self.assertEqual(streamed_arguments(events), calls[0]["function"]["arguments"])
        self.assertEqual(schema, original)
        return policy, xml

    def test_note_content_survives_protocol_conversion_and_streaming(self):
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "content": {"type": "string", "description": "Optional note body"},
            },
            "required": ["name"],
            "additionalProperties": False,
        }
        function = {"name": "test", "parameters": schema}
        chat = {"tools": [{"type": "function", "function": function}]}
        responses, _ = responses_dialect.to_chat_body(
            {"tools": [{"type": "function", **function}]},
            [{"role": "user", "content": "Create a note"}],
        )
        messages, _ = anthropic_dialect.to_chat_body(
            {
                "model": "test",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Create a note"}],
                "tools": [{"name": "test", "input_schema": schema}],
            },
            thinking_resolver=no_signed_thinking,
        )
        for body in (chat, responses, messages):
            with self.subTest(body=body):
                converted = body["tools"][0]["function"]["parameters"]
                self.assertEqual(converted, schema)
                self.check_arguments(
                    converted,
                    {"name": "Release", "content": '第一行\n"quoted"\nliteral \\n'},
                )
                # Optional means optional: a folder needs no note's body.
                self.check_arguments(converted, {"name": "Folder"})

    def test_cyclic_and_shared_alternatives_are_read_without_recursing(self):
        for keyword in ("anyOf", "oneOf"):
            with self.subTest(keyword=keyword):
                definitions = {
                    "node": {keyword: [{"$ref": "#/$defs/node"}, {"type": "string"}]}
                }
                node = {"$defs": definitions, "$ref": "#/$defs/node"}
                self.assertEqual(tool_schema.schema_types(node, node), {"string"})
                self.check_arguments(
                    {
                        "$defs": definitions,
                        "properties": {"value": {"$ref": "#/$defs/node"}},
                    },
                    {"value": "text"},
                )
        shared = {
            "$defs": {
                "text": {"type": "string"},
                "choice": {
                    "anyOf": [{"$ref": "#/$defs/text"}, {"$ref": "#/$defs/text"}]
                },
            },
            "$ref": "#/$defs/choice",
        }
        self.assertEqual(tool_schema.schema_types(shared, shared), {"string"})

    def test_shared_enumerations_are_read_once(self):
        depth = 40
        definitions = {
            f"d{i}": {
                "anyOf": [{"$ref": f"#/$defs/d{i + 1}"}, {"$ref": f"#/$defs/d{i + 1}"}]
            }
            for i in range(depth)
        }
        schema = {"$defs": definitions, "properties": {"value": {"$ref": "#/$defs/d0"}}}
        listed = {"enum": ["a", "b"]}
        for last, rule in (
            (listed, '("a" | "b")'),
            ({"anyOf": [listed, {"type": "integer"}]}, '("a" | "b" | %json '),
        ):
            with self.subTest(last=last):
                definitions[f"d{depth}"] = last
                self.assertIn(rule, argument_grammar(schema))
                self.check_arguments(schema, {"value": "b"})
        # As is the object that the root reaches through them.
        definitions[f"d{depth}"] = {"properties": {"x": {"type": "string"}}}
        self.check_arguments({"$defs": definitions, "$ref": "#/$defs/d0"}, {"x": "a"})

    def test_the_tools_that_are_not_strict_share_a_budget_of_their_own(self):
        composed = {
            "properties": {"n": {"type": "integer"}},
            "allOf": [{"properties": {f"p{i}": {} for i in range(60)}}] * 100,
        }
        policy = tool_policy({"first": composed, "second": composed})
        with mock.patch.object(tool_schema, "MAX_FRAMED_SCHEMA_BYTES", 20_000):
            types = tool_schema.ParameterTypes(policy)
        self.assertEqual(types.of("first")[0]["n"], {"integer"})
        self.assertEqual(types.of("second"), ({}, None))

    def test_framing_is_bounded_across_the_strict_tools_of_a_request(self):
        # Composition and root copies can make framed schemas exponential.
        wide = {
            "anyOf": [
                {
                    "properties": {f"b{i}_{j}": {"type": "integer"} for j in range(5)},
                    "additionalProperties": {"type": "string", "description": str(i)},
                }
                for i in range(30)
            ]
        }
        copies = {
            "$defs": {"x": {"type": "integer"}},
            "properties": {f"p{i}": {"$ref": "#/$defs/x"} for i in range(200)},
        }
        nested = {"$defs": {"d16": {"properties": {"x": {"type": "integer"}}}}}
        for i in range(16):
            ref = {"$ref": f"#/$defs/d{i + 1}"}
            narrower = {"allOf": [ref, {"properties": {"x": {"minimum": i}}}]}
            nested["$defs"][f"d{i}"] = {"anyOf": [ref, narrower]}
        nested["$ref"] = "#/$defs/d0"
        half = {"properties": {"x": {"description": "d" * 12_000}}}
        with mock.patch.object(tool_schema, "MAX_FRAMED_SCHEMA_BYTES", 20_000):
            tool_schema.tool_grammar(strict_policy(half), False, chat_format=QWEN)
            for name, schemas in (
                ("wide union", [wide]),
                ("root copies", [copies]),
                ("nested alternatives", [nested]),
                ("two tools", [half, half]),
            ):
                with (
                    self.subTest(name),
                    self.assertRaisesRegex(APIError, "too complex") as caught,
                ):
                    tool_schema.tool_grammar(
                        strict_policy(*schemas), False, chat_format=QWEN
                    )
                self.assertEqual(caught.exception.status, 400)

    def test_references_chained_past_the_stack_declare_no_types(self):
        # Such a chain escapes the depth check: a strict tool's request is refused.
        def chain(length, link, end):
            links = {f"d{i}": link(f"#/$defs/d{i + 1}") for i in range(length)}
            return {"$defs": {**links, f"d{length}": end}}

        def all_of(ref):
            return {"allOf": [{"$ref": ref}]}

        def reference(ref):
            return {"$ref": ref}

        city = {"properties": {"city": {"type": "integer"}}}
        deep = (
            {"$ref": "#/$defs/d0", **chain(600, all_of, city)},
            {"$ref": "#/$defs/d0", **chain(1100, reference, city)},
            {
                "properties": {"city": {"$ref": "#/$defs/d0"}},
                **chain(1100, reference, {"type": "integer"}),
            },
        )
        call = (
            "<tool_call>\n<function=t0>\n<parameter=city>\n3\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        for index, schema in enumerate(deep):
            with self.subTest(index=index):
                _, calls, _ = read_output(call, tool_policy({"t0": schema}))
                self.assertEqual(calls[0]["function"]["arguments"], '{"city":"3"}')
                with self.assertRaises(APIError) as caught:
                    tool_schema.tool_grammar(
                        strict_policy(schema), False, chat_format=QWEN
                    )
                self.assertEqual(caught.exception.status, 400)
        shallow = {"$ref": "#/$defs/d0", **chain(100, all_of, city)}
        _, calls, _ = read_output(call, tool_policy({"t0": shallow}))
        self.assertEqual(calls[0]["function"]["arguments"], '{"city":3}')
        tool = {"function": {"name": "weather", "parameters": deep[0]}}
        for stream in (False, True):
            with self.subTest(stream=stream):
                harness = partial.character_harness(partial.PARIS)
                self.addCleanup(harness.close)
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    chat_body(tools=[tool], stream=stream),
                )
                self.assertEqual(status, 200, payload)
                items, _ = partial.chat_output(payload, stream)
                self.assertEqual(items, [("call", '{"city":"Paris"}')])

    def test_framing_reads_keywords_of_any_kind(self):
        # A keyword of another kind constrains nothing; a cycle cannot be framed.
        a = {"a": {"type": "integer"}}

        def reaching(data):
            return {
                "type": "object",
                "default": data,
                "allOf": [{"$ref": "#/default"}],
                "properties": a,
            }

        for schema in (
            reaching(5),
            reaching({"$ref": [1]}),
            reaching({"$ref": "#/nowhere"}),
            reaching({"required": [["a"]]}),
            reaching({"required": [1, "a"]}),
            reaching({"enum": 5}),
            reaching({"if": {}, "then": 5, "anyOf": None}),
            {
                "$schema": "http://json-schema.org/draft-03/schema#",
                "type": "any",
                "properties": a,
            },
            {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "$defs": 5,
                "definitions": {"n": {"type": "integer"}},
                "properties": {"a": {"$ref": "#/definitions/n"}},
            },
        ):
            with self.subTest(schema=schema):
                self.check_arguments(schema, {"a": 7})
                policy = tool_policy({"t0": schema})
                types, _ = tool_schema.ParameterTypes(policy).of("t0")
                self.assertEqual(types, {"a": {"integer"}})
        for schema in (
            # Go writes a nil slice, map or pointer as null.
            {"properties": a, "required": None},
            {"properties": None, "allOf": [{"properties": a}]},
            {"type": None, "properties": a},
            {"type": "OBJECT", "properties": {"a": {"type": "INTEGER"}}},
            {"type": ["Object", "null"], "properties": a},
            {"properties": a, "allOf": [{"properties": {"a": {"type": "any"}}}]},
            {"type": ["null", {"type": "object"}], "properties": a},
            {"properties": a, "required": [1, {}, "a"]},
            {"properties": a, "patternProperties": None, "allOf": [5]},
            {"properties": a, "anyOf": None, "oneOf": None},
            {"properties": a, "if": None, "then": 5, "else": None},
            {"properties": a, "dependentSchemas": {"a": None}},
            {"properties": a, "$ref": 5},
            {"properties": a, "$ref": "#/$defs/missing"},
            {"properties": a, "$ref": "https://example.com/arguments"},
        ):
            with self.subTest(schema=schema):
                policy = tool_policy({"t0": schema})
                types, _ = tool_schema.ParameterTypes(policy).of("t0")
                self.assertEqual(types, {"a": {"integer"}})
        for schema in (
            {"properties": a, "allOf": [{"$ref": "#"}]},
            {"type": ["string", "null"], "properties": a},
            {"type": ["list", "null"], "properties": a},
            {"type": ["String", "NULL"], "properties": a},
        ):
            with self.subTest(schema=schema):
                policy = tool_policy({"t0": schema})
                types = tool_schema.ParameterTypes(policy).of("t0")
                self.assertEqual(types, ({}, None))

    def test_a_strict_tool_generates_the_types_its_type_names_stand_for(self):
        # Draft 3 takes any type name; a common alias stands for its JSON type.
        call = (
            "<tool_call>\n<function=t0>\n<parameter={}>\n{}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        for parameter, value, other in (
            ({"type": "int"}, 42, "4.5"),
            ({"type": "INTEGER"}, 42, "x"),
            ({"type": "float"}, 4.5, "x"),
            ({"type": "bool"}, True, "1"),
            ({"type": " Boolean "}, False, "x"),
            ({"type": "list", "items": {"type": "Int"}}, [1, 2], '["a"]'),
            ({"type": "dict", "properties": {"a": {"type": "int"}}}, {"a": 1}, "[]"),
            ({"type": "str"}, "42", None),
            ({"type": "text"}, "true", None),
            ({"type": "STRING"}, "[1]", None),
        ):
            with self.subTest(parameter=parameter):
                schema = {
                    "$schema": "http://json-schema.org/draft-03/schema#",
                    "type": "dict",
                    "properties": {"v": parameter},
                }
                policy, _ = self.check_arguments(schema, {"v": value})
                self.assertFalse(self.accepts(policy, call.format("w", "1")))
                if other is not None:
                    self.assertFalse(self.accepts(policy, call.format("v", other)))

    def test_recursive_objects_keep_json_framing(self):
        schema = {
            "type": "object",
            "$defs": {
                "node": {
                    "anyOf": [
                        {"type": "null"},
                        {
                            "type": "object",
                            "properties": {"child": {"$ref": "#/$defs/node"}},
                            "additionalProperties": False,
                        },
                    ]
                }
            },
            "properties": {"value": {"$ref": "#/$defs/node"}},
            "required": ["value"],
        }
        policy, xml = self.check_arguments(
            schema, {"value": {"child": {"child": None}}}
        )
        self.assertFalse(
            self.accepts(policy, xml.replace('{"child": null}', '"wrong"'))
        )

    def test_root_reference_and_chained_field_reference(self):
        self.check_arguments(
            {
                "$defs": {
                    "text": {"type": "string"},
                    "args": {
                        "type": "object",
                        "properties": {"value": {"$ref": "#/$defs/text"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                },
                "$ref": "#/$defs/args",
            },
            {"value": "123"},
        )

    def test_root_reference_keeps_sibling_assertions_and_object_union(self):
        schema = {
            "$defs": {
                "base": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
                "args": {"$ref": "#/$defs/base", "minProperties": 2},
            },
            "$ref": "#/$defs/args",
        }
        written = {"name": "123", "extra": "true"}
        self.check_arguments(schema, written)
        self.check_arguments(
            {
                "$defs": schema["$defs"],
                "anyOf": [{"$ref": "#/$defs/args"}, {"type": "null"}],
            },
            written,
        )

    def test_intersection_union_and_conditional_fields(self):
        self.check_arguments(
            {
                "allOf": [
                    {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                    {
                        "properties": {"count": {"type": "integer", "minimum": 1}},
                        "required": ["count"],
                    },
                ]
            },
            {"path": "123", "count": 2},
        )
        for keyword in ("anyOf", "oneOf"):
            schema = {
                keyword: [
                    {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {"number": {"type": "integer"}},
                        "required": ["number"],
                        "additionalProperties": False,
                    },
                ]
            }
            for arguments in ({"text": "123"}, {"number": 3}):
                with self.subTest(keyword=keyword, arguments=arguments):
                    self.check_arguments(schema, arguments)
        self.check_arguments(
            {
                "type": "object",
                "properties": {"kind": {"enum": ["file", "text"]}},
                "required": ["kind"],
                "if": {"properties": {"kind": {"const": "file"}}},
                "then": {
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                "else": {
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            },
            {"kind": "file", "path": "src/main.py"},
        )

    def test_dynamic_names_and_cross_field_assertions_compile(self):
        # The assertions across fields go unenforced.
        self.check_arguments(
            {
                "type": "object",
                "patternProperties": {"^x_": {"type": "integer"}},
                "additionalProperties": False,
                "minProperties": 1,
                "maxProperties": 2,
            },
            {"x_a": 3},
        )
        # Strict closing leaves no room for the property dependentRequired names.
        policy, xml = self.check_arguments(
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "dependentRequired": {"a": ["b"]},
                "propertyNames": {"pattern": "^[ab]$"},
            },
            {"a": "123"},
        )
        extra = "<parameter=b>\n7\n</parameter>\n</function>"
        self.assertFalse(self.accepts(policy, xml.replace("</function>", extra)))
        self.check_arguments(
            {"type": "object", "not": {"required": ["forbidden"]}},
            {"allowed": "123"},
        )
        self.check_arguments({"enum": [{"a": "123"}, {"b": 3}]}, {"a": "123"})

    def test_additional_typed_strings_and_local_anchors(self):
        self.check_arguments(
            {"type": "object", "additionalProperties": {"type": "string"}},
            {"extra": "123"},
        )
        self.check_arguments(
            {
                "$defs": {"text": {"$anchor": "text", "type": "string"}},
                "properties": {"value": {"$ref": "#text"}},
                "required": ["value"],
            },
            {"value": "123"},
        )
        self.check_arguments(
            {
                "$defs": {"a/b": {"type": "string"}},
                "properties": {"value": {"$ref": "#/$defs/a~1b"}},
                "required": ["value"],
            },
            {"value": "123"},
        )

    def test_generic_name_rule_cannot_reencode_declared_strings(self):
        policy, _ = self.check_arguments(
            {
                "properties": {"a": {"type": "string", "const": "hello"}},
                "additionalProperties": True,
            },
            {"a": "hello", "ab": "3"},
        )
        bad = (
            '<tool_call>\n<function=t0>\n<parameter=a>\n"hello"\n'
            "</parameter>\n</function>\n</tool_call>"
        )
        self.assertFalse(self.accepts(policy, bad))

    def test_extra_names_may_start_like_unused_declared_names(self):
        schema = {
            "properties": {"url": {"type": "string"}, "ab": {"type": "integer"}},
            "additionalProperties": {"type": "integer"},
        }
        for extra in ("user-agent", "urls", "u", "a", "abc"):
            with self.subTest(extra=extra):
                self.check_arguments(schema, {extra: 1})
        # Declared names still appear once, and forbidden ones not at all.
        policy, xml = self.check_arguments(
            schema,
            {"url": "x", "ab": 1, "user-agent": 2},
        )
        repeated = "<parameter=url>\nx\n</parameter>\n</function>"
        self.assertFalse(self.accepts(policy, xml.replace("</function>", repeated)))
        policy, xml = self.check_arguments(
            {"properties": {"secret": False}, "additionalProperties": {}},
            {"secrets": "1"},
        )
        self.assertFalse(self.accepts(policy, xml.replace("secrets", "secret")))

    def test_a_listed_string_that_spells_a_number_stays_a_string(self):
        schema = {
            "properties": {
                "mixed": {"enum": ["12", 3]},
                "typed": {"type": ["string", "integer"], "enum": ["auto", "10"]},
                "constant": {"anyOf": [{"const": "true"}, {"type": "null"}]},
            }
        }
        self.check_arguments(schema, {"mixed": "12", "typed": "10", "constant": "true"})
        self.check_arguments(schema, {"mixed": 3, "typed": "auto", "constant": None})

    def test_tool_grammar_preserves_keyword_named_properties_and_literals(self):
        literal = {"pattern": "(?=literal)", "propertyNames": "literal"}
        references = [{"$ref": "#/x"}, {"$ref": "https://example.com/x.json"}]
        schema = {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "propertyNames": {"const": literal},
                "nested": {"enum": [literal]},
                "constant": {"const": references[0]},
                "choice": {"enum": references},
                "defaulted": {"type": "object", "default": references[1]},
                "shown": {"type": "object", "examples": references},
                "linked": {"type": "array", "items": {"$ref": "#/$defs/x"}},
            },
            "$defs": {"x": {"type": "integer"}},
            "required": ["pattern", "propertyNames", "nested", "constant", "choice"],
        }
        projected = _grammar_compatible_schema(schema)
        self.assertEqual(
            projected.pop("x-guidance"),
            {"lenient": True, "whitespace_pattern": tool_schema.WHITESPACE},
        )
        self.assertEqual(projected, schema)
        grammar = argument_grammar(schema)
        self.assertFalse(LLMatcher.validate_grammar(grammar))
        # References are rebased only where they are schemas.
        for value in (literal, *references):
            text = json.dumps(value, separators=(",", ":"))
            self.assertIn(json.dumps(text), grammar)
        self.assertIn('"default":{"$ref":"https://example.com/x.json"}', grammar)
        self.assertIn('"items":{"$ref":"#/$defs/__splash_root/$defs/x"}', grammar)
        self.assertNotIn("__splash_root/x", grammar)

    def test_a_union_of_ref_members_builds_a_grammar_linear_in_its_schema(self):
        """Members that list no value are one JSON schema."""

        def grammar(members):
            definitions = {
                f"d{index}": {
                    "type": "object",
                    "properties": {f"k{index}": {"type": "integer"}},
                    "required": [f"k{index}"],
                }
                for index in range(members)
            }
            union = [{"$ref": f"#/$defs/d{index}"} for index in range(members)]
            return argument_grammar(
                {
                    "type": "object",
                    "properties": {"value": {"anyOf": union}},
                    "$defs": definitions,
                }
            )

        self.assertLessEqual(len(grammar(400)) / len(grammar(200)), 2.2)

    def test_cyclic_tool_alternatives_compile_without_recursing(self):
        runtime = FakeRuntime()
        factory = FakeConstraintFactory()
        harness = self.harness(runtime, constraint_factory=factory)
        for keyword in ("anyOf", "oneOf"):
            schema = {
                "$defs": {
                    "node": {keyword: [{"$ref": "#/$defs/node"}, {"type": "string"}]}
                },
                "properties": {"value": {"$ref": "#/$defs/node"}},
            }
            function = {"name": "test", "parameters": schema, "strict": True}
            with self.subTest(keyword=keyword):
                harness.chat(
                    tools=[{"type": "function", "function": function}],
                    tool_choice="required",
                    reasoning_effort="none",
                )
                # A value that may be a string is raw text.
                self.assertIn("/(?s:.*)/", factory.grammars[-1])
        self.assertEqual(len(runtime.requests), 2)


if __name__ == "__main__":
    unittest.main()
