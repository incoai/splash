"""Tool calls as they read out of output, and values by their declared types."""

import json
import unittest
from itertools import product

from dev.tests.server_fixtures import FakeRuntime, Harness, anthropic_body
from dev.tests.tool_output import (
    argument_grammar,
    read_output,
    streamed_arguments,
    streamed_text,
    tool_policy,
)
from server import json_codec
from server import output as model_output
from server import server as api
from server.chat_format import GLM_ARGS
from server.output import MAX_ARGUMENTS_DEPTH, MAX_NAME_LENGTH

# One level less than its call's arguments.
MAX_VALUE_DEPTH = MAX_ARGUMENTS_DEPTH - 1
# A tool whose value is an array, which reads as the JSON its text spells.
ARRAY_VALUE = {"f": {"properties": {"value": {"type": "array"}}}}

SCHEMAS = {
    "roll_cut": {
        "type": "object",
        "properties": {
            "cut_at": {"type": "string"},
            "shift": {"type": "number"},
            "new_time": {"type": "string"},
            "item": {"type": "string"},
        },
    },
    "cut_at": {
        "type": "object",
        "properties": {"time": {"type": ["string", "number"]}},
        "required": ["time"],
    },
    "note": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "additionalProperties": False,
    },
}


def call(name, *arguments):
    return (
        f"<tool_call>\n<function={name}>\n"
        + "".join(
            f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in arguments
        )
        + "</function>\n</tool_call>"
    )


# The JSON a text spells if a declared type takes it, else the text.
CONVERSIONS = (
    ({"type": "string"}, "123", "123"),
    ({"type": "string"}, "true", "true"),
    ({"type": "integer"}, "42", 42),
    ({"type": "integer"}, " 12 ", 12),
    ({"type": "integer"}, "1_000", "1_000"),
    ({"type": "integer"}, "+5", "+5"),
    ({"type": "integer"}, "012", "012"),
    ({"type": "integer"}, "4.5", 4.5),
    ({"type": "integer"}, "120000.0", 120000),
    ({"type": "integer"}, "abc", "abc"),
    ({"type": "number"}, "-0.5", -0.5),
    ({"type": "number"}, "2.0", 2),
    ({"type": "number"}, "1e3", 1000),
    ({"type": "number"}, "9007199254740992.0", 9007199254740992.0),
    ({"type": "number"}, "12345678901234567890", 12345678901234567890),
    ({"type": "number"}, "inf", "inf"),
    ({"type": "number"}, "NaN", "NaN"),
    ({"type": "boolean"}, "true", True),
    ({"type": "boolean"}, "True", True),
    ({"type": "boolean"}, " False ", False),
    ({"type": "boolean"}, "TRUE", "TRUE"),
    ({"type": ["integer", "null"]}, "None", None),
    ({"type": "integer"}, "True", "True"),
    ({"type": ["string", "boolean"]}, "True", "True"),
    ({"type": ["string", "null"]}, "None", "None"),
    ({"type": "object"}, '{"a": 1}', {"a": 1}),
    ({"type": "object"}, "{", "{"),
    ({"type": "array"}, "[1, 2]", [1, 2]),
    ({"type": "array"}, '"x"', "x"),
    ({"type": ["string", "null"]}, "null", None),
    ({"type": ["string", "null"]}, "NULL", "NULL"),
    ({"type": ["string", "null"]}, '"null"', '"null"'),
    ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "null", None),
    ({"oneOf": [{"type": "string"}, {"type": "null"}]}, "none", "none"),
    ({"type": ["string", "number"]}, "12:00", "12:00"),
    ({"type": ["string", "number"]}, "12", 12),
    ({"type": ["string", "number"]}, "2.0", 2.0),
    ({"type": ["string", "integer"]}, "0800", "0800"),
    ({"type": ["string", "integer"]}, "2.0", "2.0"),
    ({"type": ["string", "boolean"]}, "1", "1"),
    ({"type": ["string", "object"]}, "123", "123"),
    ({"type": ["string", "object"]}, '{"a": 1}', {"a": 1}),
    ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, "abc", "abc"),
    ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, "7", 7),
    ({"anyOf": [{"type": "integer"}, {}]}, "x", "x"),
    ({"allOf": [{"type": "integer"}, {"minimum": 0}]}, "5", 5),
    ({"enum": [1, 2, "x"]}, "1", 1),
    ({"enum": [1, 2, "x"]}, "x", "x"),
    ({}, '{"a": 1}', '{"a": 1}'),
    ({}, "7", "7"),
    ({}, "seven", "seven"),
    ({}, "True", "True"),
    ({"description": "a count"}, "7", "7"),
    ({"type": "str"}, "42", "42"),
    ({"type": "text"}, "true", "true"),
    ({"type": ["string", "int"]}, "12", 12),
    ({"type": ["string", "float"]}, "4.5", 4.5),
    ({"type": "bool"}, "True", True),
    ({"type": ["string", "dict"]}, '{"a": 1}', {"a": 1}),
    ({"type": ["string", "list"]}, "[1, 2]", [1, 2]),
    ({"type": "STRING"}, "42", "42"),
    ({"type": "Integer"}, "7", 7),
    ({"type": " Boolean "}, "True", True),
    ({"type": "any"}, "7", "7"),
    ({"type": "any"}, '"x"', '"x"'),
    ({"type": "any"}, "seven", "seven"),
    ({"type": ["string", "any"]}, "7", "7"),
    ({"type": ["integer", "any"]}, "7", "7"),
    ({"type": ["null", {"type": "integer"}]}, "7", "7"),
    ({"type": "integer", "allOf": [{"type": "any"}]}, "7", 7),
    ({"type": "any", "allOf": [{"type": "integer"}]}, "7", 7),
)


def unique_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) < len(keys):
        raise AssertionError(f"repeated keys: {keys}")
    return dict(pairs)


class ToolCallReadingTests(unittest.TestCase):
    def read(self, text, schemas=None):
        """The content and calls of `text`, the same in any pieces and as streamed."""
        policy = tool_policy(SCHEMAS if schemas is None else schemas)
        results = set()
        for size in (None, 1, 5):
            content, calls, events = read_output(text, policy, size=size)
            self.assertEqual(streamed_text(events), content)
            self.assertEqual(
                streamed_arguments(events),
                "".join(call["function"]["arguments"] for call in calls),
            )
            results.add(json.dumps([content, calls]))
        self.assertEqual(len(results), 1)
        return content, [
            (
                call["function"]["name"],
                json.loads(
                    call["function"]["arguments"], object_pairs_hook=unique_keys
                ),
            )
            for call in calls
        ]

    def test_values_convert_by_their_declared_types(self):
        for schema, text, value in CONVERSIONS:
            with self.subTest(schema=schema, text=text):
                tool = {"type": "object", "properties": {"value": schema}}
                _, calls = self.read(call("f", ("value", text)), {"f": tool})
                self.assertEqual(calls, [("f", {"value": value})])
                self.assertIs(type(calls[0][1]["value"]), type(value))

    def test_json_values_have_an_explicit_nesting_limit(self):
        allowed = "[" * MAX_VALUE_DEPTH + "0" + "]" * MAX_VALUE_DEPTH
        deep_array = "[" * (MAX_VALUE_DEPTH + 1) + "0" + "]" * (MAX_VALUE_DEPTH + 1)
        deep_object = (
            '{"value":' * (MAX_VALUE_DEPTH + 1) + "0" + "}" * (MAX_VALUE_DEPTH + 1)
        )
        escaped = r"brackets in a string: \"[{]}\"" * (MAX_VALUE_DEPTH + 1)
        convert = model_output.convert_value
        self.assertIsInstance(convert(allowed, {"array"}), list)
        # Too deep to write back, the value keeps its text.
        self.assertEqual(convert(deep_array, {"array"}), deep_array)
        self.assertEqual(convert(deep_object, {"object"}), deep_object)
        # Text that reads as none of the types is the JSON value it spells.
        self.assertEqual(convert(json.dumps(escaped), {"integer"}), escaped)
        # The arguments of a call holding the deepest value read back.
        _, calls, _ = read_output(
            "<tool_call>\n<function=f>\n"
            f"<parameter=value>\n{allowed}\n</parameter>\n"
            "</function>\n</tool_call>",
            tool_policy(ARRAY_VALUE),
        )
        arguments = json_codec.loads(calls[0]["function"]["arguments"])
        self.assertEqual(arguments, {"value": json.loads(allowed)})

    def test_the_deepest_arguments_read_back_in_a_messages_history(self):
        # A Messages history carries arguments as an object five levels into its body.
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)

        def history(arguments):
            return anthropic_body(
                tools=[{"name": "f", "input_schema": {"type": "object"}}],
                messages=[
                    {"role": "user", "content": "hello"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "f",
                                "input": arguments,
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": "ok",
                            }
                        ],
                    },
                ],
            )

        for depth in (MAX_VALUE_DEPTH, MAX_VALUE_DEPTH + 1):
            with self.subTest(depth=depth):
                value = "[" * depth + "0" + "]" * depth
                _, calls, _ = read_output(
                    "<tool_call>\n<function=f>\n"
                    f"<parameter=value>\n{value}\n</parameter>\n"
                    "</function>\n</tool_call>",
                    tool_policy(ARRAY_VALUE),
                )
                # The input a complete Messages response holds.
                arguments = json_codec.loads(calls[0]["function"]["arguments"])
                # A value one level deeper keeps its text.
                expected = json.loads(value) if depth == MAX_VALUE_DEPTH else value
                self.assertEqual(arguments, {"value": expected})
                harness.post("/v1/messages", history(arguments))
        # Arguments one level deeper than the server writes would not read back.
        deeper = {
            "value": json.loads(
                "[" * MAX_ARGUMENTS_DEPTH + "0" + "]" * MAX_ARGUMENTS_DEPTH
            )
        }
        self.assertEqual(
            harness.request("POST", "/v1/messages", history(deeper))[0], 400
        )

    def test_tool_parser_preserves_enum_edge_whitespace(self):
        schema = {
            "type": "object",
            "properties": {"text": {"type": "string", "enum": [" edge "]}},
        }
        text = (
            "<tool_call>\n<function=echo>\n"
            "<parameter=text>\n edge \n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls, _ = read_output(text, tool_policy({"echo": schema}))
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]), {"text": " edge "}
        )
        # An enumerated value may hold the tags, but not the close after a value.
        for value, framing in (
            ("a</parameter>b", False),
            ("x<parameter=y", False),
            ("f</function>g", False),
            ("bad\n</parameter>\nvalue", True),
        ):
            schema = {
                "type": "object",
                "properties": {"text": {"type": "string", "enum": [value]}},
            }
            with self.subTest(value=value):
                if not framing:
                    self.assertIn(json.dumps(value), argument_grammar(schema))
                    continue
                with self.assertRaisesRegex(api.APIError, "XML framing"):
                    argument_grammar(schema)

    def test_a_call_that_names_no_function_reads_as_its_text(self):
        # Nothing of a call has streamed by the time its name is read.
        for name in ("", "  ", "x" * (MAX_NAME_LENGTH + 1)):
            nameless = call(name, ("item", "x"))
            with self.subTest(name=name[:8]):
                self.assertEqual(self.read(nameless), (nameless, []))
                content, calls = self.read(
                    nameless + "\n" + call("roll_cut", ("item", "y"))
                )
                self.assertEqual(
                    (content.strip(), calls), (nameless, [("roll_cut", {"item": "y"})])
                )
        # Output that ends inside the name.
        for ending in (
            "<tool_call>\n<function= ",
            "<tool_call>\n<function=" + "x" * (MAX_NAME_LENGTH + 1),
        ):
            with self.subTest(ending=ending[:24]):
                self.assertEqual(self.read(ending), (ending, []))
        # GLM's layout reads the same.
        nameless = "<tool_call>\n<arg_key>item</arg_key>\n<arg_value>x</arg_value>\n</tool_call>"
        for size in (None, 1, 5):
            content, calls, events = read_output(
                nameless, tool_policy(SCHEMAS), size=size, syntax=GLM_ARGS
            )
            self.assertEqual(
                (content, calls, streamed_text(events)), (nameless, [], nameless)
            )

    def test_a_parameter_s_name_left_open_takes_nothing_past_its_call(self):
        close = "\n</function>\n</tool_call>"
        shift = "<parameter=shift>\n1\n</parameter>"
        for name, (rest, arguments) in product(
            ("", "item", "x" * (MAX_NAME_LENGTH + 1)),
            (
                ("</tool_call>", {}),
                (close, {}),
                ("\ns1\n</parameter>" + close, {}),
                ("\n" + shift + close, {"shift": 1}),
                ("\ns1\n</parameter>\n" + shift + close, {"shift": 1}),
            ),
        ):
            with self.subTest(name=name[:8], rest=rest):
                text = "<tool_call>\n<function=roll_cut>\n<parameter=" + name + rest
                self.assertEqual(
                    self.read(text + "\nThen.\n" + call("note", ("text", "x"))),
                    ("\nThen.\n", [("roll_cut", arguments), ("note", {"text": "x"})]),
                )

    def test_edge_cases(self):
        # Calls open only where the template writes them.
        for prose in (
            "Fix the </parameter> and <function= handling.\n",
            "Wrap calls in <tool_call> tags with <function=NAME> inside.\n",
            '<tool_call>\n{"name": "roll_cut", "arguments": {}}\n</tool_call>\n',
        ):
            with self.subTest(prose=prose):
                self.assertEqual(
                    self.read(prose + call("roll_cut", ("item", "x"))),
                    (prose, [("roll_cut", {"item": "x"})]),
                )
        # The first value has streamed, so the arguments stay valid JSON.
        repeated = call("roll_cut", ("item", "a"), ("shift", "1"), ("item", "b"))
        self.assertEqual(
            self.read(repeated)[1], [("roll_cut", {"item": "a", "shift": 1})]
        )
        # A const converts as an enum of its value.
        schema = {
            "type": "object",
            "properties": {"n": {"const": 5}, "on": {"const": True}},
        }
        self.assertEqual(
            self.read(call("f", ("n", "5"), ("on", "true")), {"f": schema})[1],
            [("f", {"n": 5, "on": True})],
        )
        # With or without the call's close (#231).
        for closed in (
            call("roll_cut"),
            call("roll_cut").removesuffix("\n</tool_call>"),
        ):
            with self.subTest(closed=closed):
                self.assertEqual(self.read(closed + "\nDone.")[0].strip(), "Done.")
        # Whatever its values: a string, or one its schema gives no type.
        for function, name in (
            ("roll_cut", "cut_at"),
            ("roll_cut", "count"),
            ("note", "count"),
        ):
            with self.subTest(function=function, name=name):
                cut = (
                    f"<tool_call>\n<function={function}>\n<parameter=item>\ns1\n"
                    f"</parameter>\n<parameter={name}>\n12:"
                )
                content, calls, events = read_output(
                    cut, tool_policy(SCHEMAS), incomplete=True
                )
                self.assertEqual((content, calls), ("", []))
                self.assertEqual(streamed_arguments(events), "")
        # Types are read through local references, a recursive model's among them.
        point = {
            "type": "object",
            "properties": {"point": {"$ref": "#/$defs/Point"}},
            "$defs": {"Point": {"type": "object"}},
        }
        node = {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "size": {"type": "integer"},
                        "children": {
                            "type": "array",
                            "items": {"$ref": "#/$defs/Node"},
                        },
                    },
                }
            },
            "$ref": "#/$defs/Node",
        }
        for schema, arguments, expected in (
            (point, (("point", '{"x": 1}'),), {"point": {"x": 1}}),
            (
                node,
                (("name", "root"), ("size", "3"), ("children", "[]")),
                {"name": "root", "size": 3, "children": []},
            ),
        ):
            with self.subTest(schema=schema):
                self.assertEqual(
                    self.read(call("f", *arguments), {"f": schema})[1],
                    [("f", expected)],
                )

    def test_every_call_one_piece_of_output_holds_is_read(self):
        # A speculative step can bring several whole calls at once.
        text = "\n".join(
            call("roll_cut", ("item", f"s{index}"), ("shift", str(index)))
            for index in range(4)
        )
        self.assertEqual(
            self.read(text)[1],
            [("roll_cut", {"item": f"s{index}", "shift": index}) for index in range(4)],
        )

    def test_closing_tags_repeated_after_a_call_leave_its_arguments(self):
        self.assertEqual(
            self.read(call("note", ("text", "p9")) + "</function></tool_call>"),
            ("</function></tool_call>", [("note", {"text": "p9"})]),
        )

    def test_values_that_spell_no_json_of_their_type_stay_text(self):
        # A value that is not JSON drops no other call.
        schema = {
            "type": "object",
            "properties": {
                "values": {"type": "array", "items": {"type": "number"}},
                "ids": {"type": "array"},
                "label": {"type": "string"},
                "flag": {"type": "boolean"},
                "place": {"anyOf": [{"type": "string"}, {"type": "object"}]},
            },
        }
        for argument, expected in (
            (("values", "[1.5, NaN, 3.0]"), "[1.5, NaN, 3.0]"),
            (("ids", "{1, 2, 3}"), "{1, 2, 3}"),
            (("label", "null"), "null"),
            (("flag", "yes"), "yes"),
            (("flag", "True"), True),
            (("place", '{"city": "Paris"}'), {"city": "Paris"}),
            (("place", "Paris"), "Paris"),
        ):
            with self.subTest(argument=argument):
                self.assertEqual(
                    self.read(call("f", argument), {"f": schema})[1],
                    [("f", {argument[0]: expected})],
                )
        self.assertEqual(
            len(
                self.read(
                    call("f", ("ids", "{1, 2, 3}")) + call("f", ("label", "next")),
                    {"f": schema},
                )[1]
            ),
            2,
        )


if __name__ == "__main__":
    unittest.main()
