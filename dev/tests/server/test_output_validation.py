import json
import unittest
from itertools import product
from unittest import mock

from referencing._core import Resolver

from dev.tests.server_fixtures import FakeConstraintFactory, FakeRuntime, Harness, Plan
from server import output as model_output
from server import schema_validation, tool_schema
from server import server as api


def _values(value):
    """How many JSON values `value` is and holds."""
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, list):
        return 1
    return 1 + sum(map(_values, value))


class OutputValidationTests(unittest.TestCase):
    """A structured answer checked against its response format. Tool calls
    go unchecked."""

    def test_evaluation_failures_are_distinct_from_invalid_output(self):
        schema = {"type": "string", "pattern": "^Paris$"}
        _, validator = tool_schema.normalize_response_format(
            {"type": "json_schema", "json_schema": {"schema": schema}}
        )

        def validate(value):
            model_output.validate_response_content(value, validator)

        for failure in (TimeoutError(), schema_validation.regex.error("test")):
            with (
                self.subTest(failure=type(failure).__name__),
                mock.patch.object(
                    schema_validation.regex, "search", side_effect=failure
                ),
            ):
                with self.assertRaises(api.APIError) as caught:
                    validate('"Paris"')
                self.assertEqual(caught.exception.status, 500)
                self.assertEqual(caught.exception.code, "output_validation_failed")
        with self.assertRaises(api.APIError) as caught:
            validate('"London"')
        self.assertEqual(caught.exception.status, 500)
        self.assertEqual(caught.exception.code, "invalid_model_output")

    def test_reference_lookup_crashes_are_evaluation_failures(self):
        # referencing's draft 3 crawls an extends object's keys as schemas once a
        # lookup scans the document, here for the nested id; the AttributeError
        # escaped validation as an internal server error. A response format
        # holding extends is refused before generation (the grammar does not
        # enforce it), so the validator is built directly.
        schema = {
            "$schema": "http://json-schema.org/draft-03/schema#",
            "type": "object",
            "extends": {"type": "object"},
            "definitions": {"q": {"type": "string"}},
            "properties": {
                "a": {
                    "id": "https://other.invalid/x.json",
                    "type": "object",
                    "properties": {"b": {"$ref": "#/definitions/q"}},
                }
            },
        }
        with self.assertRaises(api.APIError) as caught:
            tool_schema.normalize_response_format(
                {
                    "type": "json_schema",
                    "json_schema": {"schema": schema, "strict": True},
                }
            )
        self.assertEqual(caught.exception.status, 400)
        validator = schema_validation.build_validator(schema)
        with self.assertRaises(api.APIError) as caught:
            model_output.validate_response_content('{"a": {"b": "y"}}', validator)
        self.assertEqual(caught.exception.status, 500)
        self.assertEqual(caught.exception.code, "output_validation_failed")

    def test_each_reference_is_followed_once_for_each_value(self):
        # Each answer is valid. Validation that does not remember reaches the
        # last link of each chain at least 2^12 times, and the innermost value
        # of the nested answer 2^12 times, each link and level doubling it:
        # the first branch of node fails only after evaluating property a.
        # Strict mode does not look for keywords the grammar does not enforce
        # under x, a keyword no schema has, and jsonschema's unevaluated
        # keywords and $dynamicRef would follow references there without the
        # verdicts.
        depth = 12

        def chain(link, last, where="$defs"):
            links = {
                f"d{index}": link(f"#/{where}/d{index + 1}") for index in range(depth)
            }
            links[f"d{depth}"] = last
            return links

        pair = chain(lambda ref: {"allOf": [{"$ref": ref}] * 2}, {})
        # Each link also refers to the next through an $id of its own under
        # x: a dynamic scope for each path to it.
        root = "https://example.com/root"
        scopes = {
            "$id": root,
            "$defs": chain(
                lambda ref: {
                    "allOf": [{"$ref": ref}, {"$ref": ref.replace("$defs", "x")}]
                },
                {},
            ),
            "x": {
                f"d{index}": {
                    "allOf": [
                        {"$id": f"{root}/{index}", "$ref": f"{root}#/$defs/d{index}"}
                    ]
                }
                for index in range(1, depth + 1)
            },
            "$ref": "#/$defs/d0",
        }
        node = {
            "node": {"anyOf": [{"$ref": "#/$defs/open"}, {"$ref": "#/$defs/closed"}]},
            "open": {
                "type": "object",
                "properties": {"a": {"$ref": "#/$defs/node"}},
                "required": ["b"],
            },
            "closed": {
                "type": "object",
                "properties": {"a": {"$ref": "#/$defs/node"}},
                "additionalProperties": False,
            },
        }
        flat = '{"x": 3}'
        for name, schema, answer in (
            ("allOf", {"$defs": pair, "$ref": "#/$defs/d0"}, flat),
            (
                "anyOf",
                {
                    "$defs": chain(
                        lambda ref: {"anyOf": [{"$ref": ref}] * 2}, {"const": 0}
                    ),
                    "anyOf": [{"$ref": "#/$defs/d0"}, {"type": "object"}],
                },
                flat,
            ),
            (
                "unevaluatedProperties",
                {"$defs": pair, "$ref": "#/$defs/d0", "unevaluatedProperties": True},
                flat,
            ),
            (
                "unevaluatedProperties out of place",
                {
                    "$defs": pair,
                    "$ref": "#/x",
                    "x": {
                        "allOf": [{"$ref": "#/$defs/d0"}],
                        "properties": {"x": {}},
                        "unevaluatedProperties": False,
                    },
                },
                flat,
            ),
            (
                "unevaluatedItems out of place",
                {
                    "$defs": pair,
                    "$ref": "#/x",
                    "x": {
                        "allOf": [{"$ref": "#/$defs/d0"}],
                        "prefixItems": [{}],
                        "unevaluatedItems": False,
                    },
                },
                "[3]",
            ),
            ("dynamic scopes", scopes, flat),
            (
                "$dynamicRef out of place",
                {
                    "$ref": "#/x/d0",
                    "x": chain(
                        lambda ref: {"allOf": [{"$dynamicRef": ref}] * 2}, {}, "x"
                    ),
                },
                flat,
            ),
            (
                "nested",
                {"$defs": node, "$ref": "#/$defs/node"},
                '{"a":' * depth + "{}" + "}" * depth,
            ),
        ):
            _, validator = tool_schema.normalize_response_format(
                {
                    "type": "json_schema",
                    "json_schema": {"schema": schema, "strict": True},
                }
            )
            with (
                self.subTest(name),
                mock.patch.object(
                    Resolver, "lookup", autospec=True, side_effect=Resolver.lookup
                ) as lookup,
            ):
                model_output.validate_response_content(answer, validator)
                references = json.dumps(schema).count('"$ref"')
                values = _values(json.loads(answer))
                self.assertLessEqual(lookup.call_count, references * values)

    def test_what_the_grammar_drops_is_let_be_out_of_place(self):
        # A reference reaches x, a keyword no schema has, where strict mode
        # does not look for keywords the grammar does not enforce. Each of the
        # first answers breaks a keyword there, as the grammar lets the model
        # do: checking uniqueItems compares each item with each other, and the
        # unevaluated keywords and $dynamicRef follow references without the
        # verdicts. not, if, contains, disallow and oneOf's at most one branch
        # fail a value for a subschema's accepting it: under them, letting
        # uniqueItems or unevaluatedProperties be would fail the last answers,
        # which jsonschema validates, an OpenAPI union of closed kinds among
        # them.
        def at_x(subschema):
            return {"$ref": "#/x", "x": subschema, "$defs": {"never": False}}

        kinds = "#/components/schemas/"
        pets = {
            "Pet": {"oneOf": [{"$ref": kinds + "Cat"}, {"$ref": kinds + "Dog"}]},
            "Base": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        }
        for kind, sound in (("Cat", "meows"), ("Dog", "barks")):
            pets[kind] = {
                "allOf": [{"$ref": kinds + "Base"}],
                "properties": {sound: {"type": "boolean"}},
                "unevaluatedProperties": False,
            }
        pet = {"$ref": kinds + "Pet", "components": {"schemas": pets}}
        draft3 = "http://json-schema.org/draft-03/schema#"
        for schema, answer in (
            (at_x({"uniqueItems": True}), '[{"a": 1}, {"a": 1}]'),
            (at_x({"unevaluatedProperties": False}), '{"a": 1}'),
            (at_x({"unevaluatedItems": False}), "[1]"),
            (at_x({"$dynamicRef": "#/$defs/never"}), "1"),
            (at_x({"not": {}}), "1"),
            (at_x({"if": {}, "then": False}), "1"),
            (at_x({"contains": {}, "maxContains": 1}), "[1, 1]"),
            ({**at_x({"disallow": ["integer"]}), "$schema": draft3}, "1"),
            (at_x({"oneOf": [{}, {}]}), "1"),
            (at_x({"not": {"uniqueItems": True}}), "[1, 1]"),
            (at_x({"if": {"uniqueItems": True}, "then": {"maxItems": 1}}), "[1, 1]"),
            (at_x({"oneOf": [{"uniqueItems": True}, {"minItems": 2}]}), "[1, 1]"),
            (pet, '{"name": "Tom", "meows": true}'),
            (pet, '{"name": "Rex", "barks": true}'),
        ):
            _, validator = tool_schema.normalize_response_format(
                {
                    "type": "json_schema",
                    "json_schema": {"schema": schema, "strict": True},
                }
            )
            with self.subTest(schema=schema, answer=answer):
                model_output.validate_response_content(answer, validator)

    def test_a_reference_to_a_dynamic_anchor_is_let_be(self):
        # referencing resolves #node in the dynamic scope, which verdicts are
        # not kept by: t is reached on 1 first in b's scope, where #node is b,
        # which refuses 1, and then in a's, where it is a, which accepts it,
        # so a verdict kept for t would fail the answer. b reaches a's t
        # through an $id that names a. jsonschema validates the answer, and
        # llguidance lets the model write it.
        a = {
            "$id": "http://x/a",
            "$dynamicAnchor": "node",
            "anyOf": [
                {"const": 1},
                {"type": "object", "properties": {"p": {"$ref": "#/$defs/t"}}},
            ],
            "$defs": {"t": {"$ref": "#node"}},
        }
        b = {
            "$id": "http://x/b",
            "$dynamicAnchor": "node",
            "anyOf": [
                {"const": 2},
                {"type": "object", "properties": {"p": {"$ref": "#/x-p"}}},
            ],
            "x-p": {"allOf": [{"$id": "http://x/a", "$ref": "#/$defs/t"}]},
        }
        schema = {
            "anyOf": [{"$ref": "#/$defs/b"}, {"$ref": "#/$defs/a"}],
            "$defs": {"a": a, "b": b},
        }
        _, validator = tool_schema.normalize_response_format(
            {"type": "json_schema", "json_schema": {"schema": schema, "strict": True}}
        )
        model_output.validate_response_content('{"p": 1}', validator)

    def test_matching_ends_at_its_time_limit(self):
        # Each of 2,000 keys is matched to 1,000 patterns it does not match:
        # microseconds each, seconds in all.
        patterns = {f"^p{index}$": {} for index in range(1000)}
        _, validator = tool_schema.normalize_response_format(
            {
                "type": "json_schema",
                "json_schema": {
                    "schema": {"patternProperties": patterns},
                    "strict": True,
                },
            }
        )
        with mock.patch.object(schema_validation, "MATCHING_SECONDS", 0.5):
            model_output.validate_response_content('{"k": 0}', validator)
            with self.assertRaises(api.APIError) as caught:
                model_output.validate_response_content(
                    json.dumps({f"k{index}": 0 for index in range(2000)}), validator
                )
        self.assertEqual(caught.exception.status, 500)
        self.assertEqual(caught.exception.code, "output_validation_failed")
        self.assertEqual(
            caught.exception.message,
            "schema patterns exceeded their matching time limit",
        )

    def test_invalid_request_schemas_remain_client_errors(self):
        schema = {"type": 7}
        for normalize in (
            lambda: tool_schema.normalize_response_format(
                {"type": "json_schema", "json_schema": {"schema": schema}}
            ),
            lambda: tool_schema.normalize_tools(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "echo",
                            "parameters": schema,
                            "strict": True,
                        },
                    }
                ],
                "auto",
                True,
            ),
        ):
            with self.assertRaises(api.APIError) as caught:
                normalize()
            self.assertEqual(caught.exception.status, 400)
            self.assertEqual(caught.exception.code, "invalid_request_error")

    def test_protocols_report_evaluation_failure_and_accept_next_request(self):
        schema = {"type": "object", "patternProperties": {".*": {}}}
        for path, stream in product(
            ("/v1/chat/completions", "/v1/responses", "/v1/messages"),
            (False, True),
        ):
            with self.subTest(path=path, stream=stream):
                harness = Harness(
                    FakeRuntime(Plan([[10]]), Plan([[10]])),
                    constraint_factory=FakeConstraintFactory(),
                )
                body = {"model": "test-model", "stream": stream}
                if path == "/v1/responses":
                    body.update(
                        input="hello",
                        max_output_tokens=16,
                        reasoning={"effort": "none"},
                        text={
                            "format": {
                                "type": "json_schema",
                                "name": "answer",
                                "schema": schema,
                            }
                        },
                    )
                else:
                    body.update(
                        messages=[{"role": "user", "content": "hello"}], max_tokens=16
                    )
                    if path == "/v1/messages":
                        body["thinking"] = {"type": "disabled"}
                        body["output_config"] = {
                            "format": {"type": "json_schema", "schema": schema}
                        }
                    else:
                        body["reasoning_effort"] = "none"
                        body["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {"name": "answer", "schema": schema},
                        }
                try:
                    with mock.patch.object(
                        schema_validation.regex, "search", side_effect=TimeoutError
                    ):
                        status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 200 if stream else 500, payload)
                    if stream:
                        events = [
                            json.loads(line[6:])
                            for line in payload.decode().splitlines()
                            if line.startswith("data: ") and line != "data: [DONE]"
                        ]
                        errors = [
                            event["error"] for event in events if "error" in event
                        ]
                        errors += [
                            event["response"]["error"]
                            for event in events
                            if event.get("type") == "response.failed"
                        ]
                    else:
                        errors = [json.loads(payload)["error"]]
                    self.assertEqual(len(errors), 1, payload)
                    if path != "/v1/messages":
                        self.assertEqual(errors[0]["code"], "output_validation_failed")
                    self.assertEqual(
                        errors[0]["message"],
                        "schema pattern exceeded its evaluation time limit",
                    )
                    self.assertEqual(
                        errors[0]["type"],
                        "api_error" if path == "/v1/messages" else "server_error",
                    )
                    status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 200, payload)
                    self.assertNotIn(b"output_validation_failed", payload)
                    self.assertNotIn(b'"type":"error"', payload)
                finally:
                    harness.close()


if __name__ == "__main__":
    unittest.main()
