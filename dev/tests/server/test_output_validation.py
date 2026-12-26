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
        # x is a keyword no schema has, so no meta-schema checks the $id under it.
        schema = {"$ref": "#/x", "x": {"properties": {"a": {"$id": 5}}}}
        _, validator = tool_schema.normalize_response_format(
            {"type": "json_schema", "json_schema": {"schema": schema, "strict": True}}
        )
        with self.assertRaises(api.APIError) as caught:
            model_output.validate_response_content('{"a": "y"}', validator)
        self.assertEqual(caught.exception.status, 500)
        self.assertEqual(caught.exception.code, "output_validation_failed")

    def test_each_reference_is_followed_once_for_each_value(self):
        # Each link and level doubles the work of a validation that does not remember. x
        # is a keyword no schema has, where strict mode does not look.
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
        # x is a keyword no schema has. Under not, if, contains and oneOf, letting a
        # keyword be would fail an answer jsonschema validates.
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
        for schema, answer in (
            (at_x({"uniqueItems": True}), '[{"a": 1}, {"a": 1}]'),
            (at_x({"unevaluatedProperties": False}), '{"a": 1}'),
            (at_x({"unevaluatedItems": False}), "[1]"),
            (at_x({"$dynamicRef": "#/$defs/never"}), "1"),
            (at_x({"not": {}}), "1"),
            (at_x({"if": {}, "then": False}), "1"),
            (at_x({"contains": {}, "maxContains": 1}), "[1, 1]"),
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
        # referencing resolves #node in the dynamic scope, which verdicts are not kept
        # by: one kept for t would fail this valid answer.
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


class StopSearchTests(unittest.TestCase):
    def test_first_character_skip_matches_kmp_across_edge_cases(self):
        # Single-char stops, overlapping stops, repeated prefixes, and cross-chunk splits.
        cases = (
            (("\n",), ["abc", "def\nghi"], ("\n", 4), 1),
            (("abc", "bc"), ["xabc"], ("abc", 3), 3),
            (("aaa",), ["ba", "aa"], ("aaa", 3), 3),
            (("ababc",), ["xabab", "abc"], ("ababc", 5), 5),
            (("```", "\n\nHuman:"), ["hello ", "`", "`", "`world"], ("```", 8), 3),
            (("stop",), ["", "no hit here", "st"], None, 2),
        )
        for stops, chunks, expected, expected_held in cases:
            with self.subTest(stops=stops, chunks=chunks):
                searcher = model_output.StopSearch(stops)
                found = None
                for chunk in chunks:
                    found = searcher.search(chunk)
                    if found is not None:
                        break
                self.assertEqual(found, expected)
                self.assertEqual(searcher.held, expected_held)
                searcher.reset()
                self.assertEqual(searcher.held, 0)

    def test_differential_against_naive_earliest_match(self):
        import random

        rng = random.Random(2026)
        alphabet = "ab\n<"
        for _ in range(150):
            stops = tuple(
                "".join(rng.choices(alphabet, k=rng.randint(1, 6)))
                for _ in range(rng.randint(1, 4))
            )
            chunks = [
                "".join(rng.choices(alphabet, k=rng.randint(0, 12)))
                for _ in range(rng.randint(1, 8))
            ]
            searcher = model_output.StopSearch(stops)
            seen = ""
            actual = None
            expected = None
            for chunk in chunks:
                seen += chunk
                actual = searcher.search(chunk)
                # Reference: earliest stop start position in `seen` whose end falls in `seen`.
                best_start = None
                best_stop = None
                for stop in stops:
                    pos = seen.find(stop)
                    if pos >= 0 and (best_start is None or pos < best_start):
                        best_start = pos
                        best_stop = stop
                if best_start is not None:
                    expected = (best_stop, len(seen) - best_start)
                self.assertEqual(actual, expected)
                if actual is not None:
                    break
                expected_held = max(
                    (
                        n
                        for stop in stops
                        for n in range(1, min(len(stop), len(seen)) + 1)
                        if seen.endswith(stop[:n])
                    ),
                    default=0,
                )
                self.assertEqual(searcher.held, expected_held)
            searcher.reset()
            self.assertEqual(searcher.held, 0)
            self.assertEqual(searcher.search(stops[0]), (stops[0], len(stops[0])))


if __name__ == "__main__":
    unittest.main()
