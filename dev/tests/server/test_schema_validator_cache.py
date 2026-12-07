import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from jsonschema import SchemaError, ValidationError
from referencing import Resource

from server import schema_validation as validation
from server import tool_schema
from server.errors import APIError
from server.lru import LRUCache


def empty_cache(name, budget=None, count=None):
    """A patch of schema_validation's cache `name` with an empty one, of the
    server's budget and entry count unless given."""
    cache = getattr(validation, name)
    return mock.patch.object(
        validation,
        name,
        LRUCache(
            cache.budget_bytes if budget is None else budget,
            cache.capacity if count is None else count,
        ),
    )


class ValidatorCacheTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(empty_cache("_validator_cache"))

    def build(self, schema):
        return validation.build_validator(schema)

    def test_eviction_obeys_both_count_and_source_byte_limits(self):
        for count, budget in ((2, 10000), (256, 180)):
            with (
                self.subTest(count=count, budget=budget),
                empty_cache("_validator_cache", budget, count),
            ):
                for i in range(20):
                    self.build({"type": "string", "description": str(i) + "x" * 30})
                    cache = validation._validator_cache
                    self.assertLessEqual(len(cache), count)
                    self.assertLessEqual(cache.bytes, budget)
                    self.assertEqual(cache.bytes, sum(len(key) for key in cache))

    def test_cache_hit_refreshes_lru(self):
        with empty_cache("_validator_cache", count=2):
            a, b, c = ({"const": i} for i in range(3))
            first = self.build(a)
            second = self.build(b)
            self.assertIs(first, self.build(a))
            self.build(c)
            self.assertIs(first, self.build(a))
            self.assertIsNot(second, self.build(b))

    def test_oversized_schema_is_validated_without_retention(self):
        with empty_cache("_validator_cache", budget=100):
            schema = {"type": "integer", "description": "x" * 200}
            first = self.build(schema)
            self.assertTrue(first.is_valid(1))
            self.assertFalse(first.is_valid("1"))
            self.assertIsNot(first, self.build(schema))
            self.assertEqual(validation._validator_cache.bytes, 0)
            self.assertFalse(validation._validator_cache)
            with self.assertRaises(SchemaError):
                self.build({**schema, "type": "invalid"})

    def test_invalid_schema_is_not_cached(self):
        for _ in range(2):
            with self.assertRaises(SchemaError):
                self.build({"type": "invalid"})
        self.assertFalse(validation._validator_cache)
        self.assertEqual(validation._validator_cache.bytes, 0)

    def test_unevaluated_properties_cannot_reach_unbounded_patterns(self):
        # jsonschema matches these patterns with the standard-library engine,
        # which has no time limit, however the keywords are connected.
        patterns = {"patternProperties": {"^(a+)+$": {"type": "integer"}}}
        closed = {"unevaluatedProperties": False}
        draft = {"$schema": "https://json-schema.org/draft/2019-09/schema"}
        for schema in (
            {**patterns, **closed},
            {"allOf": [patterns], **closed},
            {"$ref": "#/x-stash", "x-stash": patterns, **closed},
            {**draft, **patterns, **closed},
        ):
            with self.subTest(schema=schema), self.assertRaises(APIError) as caught:
                self.build(schema)
            self.assertEqual(caught.exception.status, 400)
        self.assertFalse(validation._validator_cache)
        self.assertFalse(self.build(patterns).is_valid({"aa": "1"}))
        # Alone, unevaluatedProperties is let be.
        validator = self.build({"properties": {"a": {}}, **closed})
        self.assertTrue(validator.is_valid({"b": 1}))

    def test_references_keep_patterns_bounded(self):
        # A reference into an unknown keyword reaches a $schema the build
        # leaves, and jsonschema would validate there with that dialect's
        # class, which matches patterns with the unbounded standard engine.
        for container, dialect in (
            ("$defs", "https://json-schema.org/draft/2020-12/schema"),
            ("x-stash", "https://json-schema.org/draft/2020-12/schema"),
            ("x-stash", "http://json-schema.org/draft-07/schema#"),
        ):
            target = {"$schema": dialect, "type": "string", "pattern": "^a+$"}
            validator = self.build(
                {"$ref": f"#/{container}/s", container: {"s": target}}
            )
            with (
                self.subTest(container=container, dialect=dialect),
                mock.patch.object(validation.regex, "search", side_effect=TimeoutError),
                self.assertRaises(validation.SchemaEvaluationError),
            ):
                validator.is_valid("aa")

    def refuse(self, schema, refusal):
        with self.assertRaises(APIError) as caught:
            tool_schema.normalize_response_format(
                {"type": "json_schema", "json_schema": {"schema": schema}}
            )
        self.assertEqual(caught.exception.status, 400)
        self.assertEqual(caught.exception.code, "invalid_request_error")
        self.assertIn(refusal, caught.exception.message)

    def test_patterns_are_refused_past_the_repeats_validation_compiles(self):
        # The regex module writes out each counted repeat as it compiles a
        # pattern, beyond any time limit: the larger of these would take
        # gigabytes, the nested ones hundreds.
        limit = validation.MAX_PATTERN_REPETITIONS
        repeats = f"repeat more than {limit} items"
        # check_schema holds a pattern keyword to what re reads, and not a
        # draft 4 patternProperties key, which the regex module reads as it
        # reads it.
        draft4 = {"$schema": "http://json-schema.org/draft-04/schema#"}
        for schema, refusal in (
            ({"type": "string", "pattern": f"x|a{{{limit + 1}}}"}, repeats),
            # A class is written out member by member.
            ({"pattern": f"x|[ac]{{{limit // 2 + 1}}}"}, repeats),
            ({"patternProperties": {"^x$|a{100000000}": {}}}, repeats),
            ({"pattern": "x|(?:(?:a{1000}){1000}){1000}"}, repeats),
            # '+' writes out what it repeats twice.
            ({"pattern": "x|" + "(?:" * 30 + "a" + ")+" * 30}, repeats),
            # The regex module keeps the members and branches re's parser
            # merges.
            ({"pattern": "x|[" + "a-z" * 1000 + "]{10}"}, repeats),
            ({"pattern": "x|(?:" + "|".join("a" * 1000) + "){10}"}, repeats),
            (
                {
                    "properties": {
                        "a": {"pattern": f"a{{{limit // 2 + 1}}}"},
                        "b": {"pattern": f"b{{{limit // 2}}}"},
                    }
                },
                repeats,
            ),
            # The regex module reads a count where re reads text.
            ({"pattern": "(?x)x|a{1 00000000}"}, repeats),
            ({**draft4, "patternProperties": {r"\p{L}|a{100000000}": {}}}, repeats),
            # It compiles the group again for the call in the look-behind,
            # and again for the one under a fuzzy match.
            (
                {
                    **draft4,
                    "patternProperties": {"x|(a{4000})(?<=(?1))(?:(?1)){e<=1}": {}},
                },
                repeats,
            ),
            # Each \X is six items.
            ({**draft4, "patternProperties": {r"x|\X{1700}": {}}}, repeats),
            # Nested deeper than its parser recurses here.
            ({**draft4, "patternProperties": {"(?:" * 300 + ")" * 300: {}}}, "deep"),
            ({**draft4, "patternProperties": {"(?:" * 600 + ")" * 600: {}}}, "deep"),
            # Full case folding writes out a class as a branch of every
            # character it holds that folds to several.
            ({**draft4, "patternProperties": {"(?fi)x|[ß-ﬀ]": {}}}, "folds case"),
        ):
            with self.subTest(schema=schema):
                self.refuse(schema, refusal)
        self.assertFalse(validation._validator_cache)
        # A pattern used twice is compiled once, and the characters a pattern
        # spells are not counted.
        pattern = f"x|a{{{limit}}}"
        twice = {"properties": {"a": {"pattern": pattern}, "b": {"pattern": pattern}}}
        self.assertTrue(self.build(twice).is_valid({"a": "x"}))
        words = "|".join(f"w{index:04}" for index in range(2000))
        self.assertTrue(self.build({"pattern": f"^(?:{words})$"}).is_valid("w1999"))
        email = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
        self.assertTrue(self.build({"pattern": email}).is_valid("a@b.io"))
        # A call in the group's own direction compiles no copy.
        for key in ("x|(a{4000})(?1)", r"x|\X{1600}"):
            self.build({**draft4, "patternProperties": {key: {}}})

    def test_patterns_are_counted_no_further_than_the_bound(self):
        # The regex module compiles a group again for a call from a
        # look-behind and for one under a fuzzy match: twenty nested groups so
        # called are forty copies of what the innermost holds, 80,840 items
        # to count to the end, and 300 around 30,000 characters took 21 s.
        limit = validation.MAX_PATTERN_REPETITIONS
        calls = "".join(f"(?<=(?{i}))(?:(?{i})){{e<=1}}" for i in range(1, 21))
        pattern = "x|" + "(" * 20 + "a" * 2000 + ")" * 20 + calls
        # Each item of a copy counts one.
        self.assertEqual(validation._repetitions(pattern), limit + 1)
        # Nor are a schema's patterns counted past the bound in all: the first
        # two of these pass it.
        schema = {
            "properties": {
                name: {"pattern": f"{name}|a{{{limit // 2 + 1}}}"} for name in "abc"
            }
        }
        with mock.patch.object(
            validation, "_repetitions", wraps=validation._repetitions
        ) as counted:
            self.refuse(schema, "repeat more than")
        self.assertEqual(counted.call_count, 2)

    def test_patterns_count_where_validation_reaches_them(self):
        # Validation compiles the patterns of each schema it evaluates, where
        # a schema can stand or a $ref leads, under any key.
        reached = {"type": "string", "pattern": "x|a{100000000}"}
        schemas = "#/components/schemas/"
        root = "https://example.com/root"
        for schema in (
            {
                "$ref": schemas + "A",
                "components": {"schemas": {"A": {"$ref": schemas + "B"}, "B": reached}},
            },
            {"$ref": "#/examples/0", "examples": [reached]},
            # a reads its $ref against its own $id.
            {
                "$id": "https://example.com/root",
                "x-stash": {},
                "$defs": {
                    "a": {
                        "$id": "https://example.com/a",
                        "$ref": "#/x-stash",
                        "x-stash": reached,
                    }
                },
                "$ref": "#/$defs/a",
            },
            {"$ref": "#/x-stash", "x-stash": {"dependentSchemas": {"a": reached}}},
            # additionalProperties matches a key to each pattern a list names.
            {
                "$ref": "#/x-stash",
                "x-stash": {
                    "additionalProperties": False,
                    "patternProperties": ["x|a{100000000}"],
                },
            },
            # Under the root's URI a $ref finds the root until a lookup crawls
            # the document, and then the last resource crawling finds there.
            {
                "$id": root,
                "properties": {"a": {"$ref": "#/x-stash"}},
                "x-stash": reached,
                "$defs": {"again": {"$id": root, "x-stash": {}}},
            },
            {
                "$id": root,
                "properties": {"a": {"$ref": "#start"}},
                "x-stash": {},
                "$defs": {
                    "start": {"$anchor": "start", "$ref": "#/x-stash"},
                    "again": {"$id": root, "x-stash": reached},
                },
            },
            # Crawling fails on an $id that is no URI, but a pointer into the
            # root needs no crawl.
            {
                "$id": root,
                "properties": {"a": {"$ref": "#/x-stash"}},
                "x-stash": reached,
                "$defs": {"bad": {"$id": "http://["}},
            },
        ):
            with self.subTest(schema=schema):
                self.refuse(schema, "repeat more than")
        # Data is no schema, and neither is what nothing reaches.
        unreached = {"pattern": "x|a{100000000}"}
        for schema in (
            {"examples": [unreached, {"pattern": ":-)"}, {"pattern": r"\p{L}+"}]},
            {"properties": {"a": {"default": unreached, "enum": [unreached]}}},
            {"$defs": {"unused": unreached}},
            # Validation lets not be.
            {"$ref": "#/x-stash", "x-stash": {"not": unreached}},
            # Nothing reads b's $id, so its $ref is to nothing.
            {
                "properties": {"p": {"$ref": "#/x/b"}},
                "x": {
                    "b": {
                        "$id": "https://example.com/b",
                        "properties": {"q": {"$ref": "#/c"}},
                        "c": unreached,
                    }
                },
            },
            # Nor can validation follow a pointer by a name into a list.
            {"anyOf": [{"type": "integer"}, {"$ref": "#/x/y"}], "x": [unreached]},
            # Nor an anchor, where crawling fails on an $id that is no URI.
            {
                "$id": root,
                "properties": {"a": {"$ref": "#start"}},
                "$defs": {
                    "start": {"$anchor": "start", **unreached},
                    "bad": {"$id": "http://["},
                },
            },
        ):
            with self.subTest(schema=schema):
                self.build(schema)
        # A boolean schema holds no pattern.
        self.assertTrue(self.build(True).is_valid({"a": "x"}))
        self.assertFalse(self.build(False).is_valid(1))
        # Validation reaching a cannot resolve t's $ref, to a name a
        # $dynamicAnchor declares, in a dynamic scope that holds a's $id,
        # which no crawl registers: it raises there and goes no further.
        anchored = {
            "$id": root,
            "type": "object",
            "properties": {"p": {"type": "integer"}},
            "dependentSchemas": {"p": {"properties": {"q": {"$ref": "#/x/s"}}}},
            "x": {
                "s": {
                    "properties": {
                        "a": {
                            "$id": "https://example.com/elsewhere",
                            "$ref": root + "#/$defs/t",
                        }
                    }
                }
            },
            "$defs": {
                "t": {"$ref": "#node"},
                "n": {"$dynamicAnchor": "node", "type": "string"},
            },
        }
        self.assertTrue(self.build(anchored).is_valid({"p": 1}))
        # re cannot read an OpenAPI name pattern, and llguidance compiles it.
        name = {"type": "string", "pattern": r"^[\p{L} '-]+$"}
        validator = self.build(
            {"$ref": schemas + "Name", "components": {"schemas": {"Name": name}}}
        )
        self.assertTrue(validator.is_valid("José"))
        self.assertFalse(validator.is_valid("J0"))
        # The regex module compiles nothing of a pattern it cannot compile: it
        # takes '/users/{id}' for a fuzzy match's limits, '(?u)(?a)' sets two
        # encodings, and '(?V0)(?V1)' two versions.
        for pattern in ("/users/{id}", "*.py", "a)", "(?u)(?a)", "(?V0)(?V1)"):
            with self.subTest(pattern=pattern):
                self.build({"$ref": "#/x-stash", "x-stash": {"pattern": pattern}})

    def test_the_walk_crawls_the_document_once(self):
        # referencing crawls the whole document, every schema of it, on each
        # lookup of an anchor or an $id from a registry it has not crawled,
        # and the walk to the patterns looks up every $ref.
        anchored = {
            "properties": {f"p{i}": {"$ref": f"#a{i}"} for i in range(50)},
            "$defs": {f"d{i}": {"$anchor": f"a{i}"} for i in range(50)},
        }
        bundled = {
            "$id": "https://example.com/root",
            "properties": {f"p{i}": {"$ref": f"d{i}"} for i in range(50)},
            "$defs": {f"d{i}": {"$id": f"d{i}"} for i in range(50)},
        }
        for schema in (anchored, bundled):
            with (
                self.subTest(schema=schema),
                mock.patch.object(
                    Resource,
                    "subresources",
                    autospec=True,
                    side_effect=Resource.subresources,
                ) as crawled,
            ):
                self.build(schema)
            # The root, its 50 properties and its 50 definitions.
            self.assertEqual(crawled.call_count, 101)

    def test_references_keep_their_dialect(self):
        # The draft-07 target's items list is a schema per position, which
        # the document's 2020-12 dialect would refuse.
        target = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "items": [{"type": "string"}],
            "additionalItems": False,
        }
        validator = self.build({"$ref": "#/x-stash/s", "x-stash": {"s": target}})
        self.assertTrue(validator.is_valid(["a"]))
        self.assertFalse(validator.is_valid(["a", 1]))
        # A schema both dialects reach is read in each: draft 7 reads
        # dependencies, and 2020-12 does not.
        validator = self.build(
            {
                "allOf": [{"$ref": "#/$defs/t"}, {"$ref": "#/x-stash/s"}],
                "$defs": {"t": {"dependencies": {"a": ["b"]}}},
                "x-stash": {"s": {**target, "allOf": [{"$ref": "#/$defs/t"}]}},
            }
        )
        validator.validate({"a": 1, "b": 2})
        with self.assertRaises(ValidationError):
            validator.validate({"a": 1})

    def test_caller_mutation_does_not_change_cached_validator(self):
        schema = {"properties": {"x": {"type": "integer"}}}
        first = self.build(schema)
        schema["properties"]["x"]["type"] = "string"
        second = self.build(schema)
        self.assertTrue(first.is_valid({"x": 1}))
        self.assertFalse(first.is_valid({"x": "1"}))
        self.assertFalse(second.is_valid({"x": 1}))
        self.assertTrue(second.is_valid({"x": "1"}))

    def test_concurrent_misses_account_for_one_entry(self):
        barrier = threading.Barrier(4)
        bounded_class = validation._bounded_class

        def delayed_class(base):
            barrier.wait(timeout=5)
            return bounded_class(base)

        with (
            mock.patch.object(validation, "_bounded_class", delayed_class),
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            results = list(pool.map(self.build, [{"type": "integer"}] * 4))
        self.assertTrue(all(v is results[0] for v in results))
        cache = validation._validator_cache
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.bytes, sum(len(key) for key in cache))


class SchemaCheckCacheTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(empty_cache("_checked_schemas"))
        self.enterContext(empty_cache("_validator_cache"))

    @staticmethod
    def tools(*schemas, strict=False):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": f"t{index}",
                    "parameters": schema,
                    "strict": strict,
                },
            }
            for index, schema in enumerate(schemas)
        ]
        return tool_schema.normalize_tools(tools, "auto", True)

    def test_strict_tool_schemas_are_checked_once_without_validators(self):
        schemas = [{"type": "object", "properties": {"x": {"type": "integer"}}}] * 2
        self.tools(*schemas, strict=True)
        self.assertEqual(len(validation._checked_schemas), 1)
        # Response formats keep the validators' slots to themselves.
        self.assertFalse(validation._validator_cache)
        # The next turn's tools are not checked again, and a tool that is
        # not strict, whose schema builds no grammar, is not checked at all.
        with mock.patch.object(validation.validators, "validator_for") as check:
            self.tools(*schemas, strict=True)
            self.tools({"type": "object", "properties": {"y": {}}})
        check.assert_not_called()

    def test_invalid_tool_schema_is_checked_once(self):
        # A strict tool's is refused, as its client may send it again; any
        # other tool keeps its schema unchecked.
        with self.assertRaises(APIError) as first:
            self.tools({"type": "invalid"}, strict=True)
        self.assertEqual(first.exception.status, 400)
        self.assertTrue(
            first.exception.message.startswith("invalid tool schema for t0: ")
        )
        self.assertEqual(len(validation._checked_schemas), 1)
        with mock.patch.object(validation.validators, "validator_for") as check:
            with self.assertRaises(APIError) as again:
                self.tools({"type": "invalid"}, strict=True)
            _, policy = self.tools({"type": "invalid"})
        check.assert_not_called()
        self.assertEqual(again.exception.message, first.exception.message)
        self.assertEqual(policy.schemas, {"t0": {"type": "invalid"}})

    def test_eviction_obeys_both_count_and_source_byte_limits(self):
        for count, budget in ((2, 10000), (1024, 180)):
            with (
                self.subTest(count=count, budget=budget),
                empty_cache("_checked_schemas", budget, count),
            ):
                for i in range(20):
                    validation.check_schema(
                        {"type": "string", "description": str(i) + "x" * 30}
                    )
                    checked = validation._checked_schemas
                    self.assertLessEqual(len(checked), count)
                    self.assertLessEqual(checked.bytes, budget)
                    self.assertEqual(checked.bytes, sum(len(key) for key in checked))

    def test_tools_take_schemas_only_a_validator_could_not_evaluate(self):
        # Calls are not validated, so a strict tool's schema need only be
        # valid; a response format is, and refuses what jsonschema would
        # evaluate without bounds.
        schema = {"patternProperties": {"^a": {}}, "unevaluatedProperties": False}
        self.tools(schema, strict=True)
        with self.assertRaises(APIError):
            tool_schema.normalize_response_format(
                {"type": "json_schema", "json_schema": {"schema": schema}}
            )


class PatternCheckCacheTests(unittest.TestCase):
    def test_pattern_checks_are_kept_within_a_byte_budget(self):
        # A request's patterns may be as large as its body. The checks of
        # those the grammar compiler takes are kept within a budget of the
        # patterns' bytes as well as of their count: one larger than the
        # budget is not kept, and one that would outgrow it drops the least
        # recently used.
        validate = tool_schema.LLMatcher.validate_grammar
        with (
            mock.patch.object(
                tool_schema,
                "_pattern_checks",
                LRUCache(4096, tool_schema.PATTERN_CHECK_CACHE_SIZE),
            ),
            mock.patch.object(tool_schema, "LLMatcher") as matcher,
        ):
            matcher.validate_grammar.side_effect = validate
            for pattern, checks in (
                ("a" * 1500, 1),
                ("a" * 1500, 1),
                ("b" * 5000, 2),
                ("b" * 5000, 3),
                ("a" * 1500, 3),
                ("c" * 1500, 4),
                ("d" * 1500, 5),
                ("a" * 1500, 6),
            ):
                self.assertTrue(tool_schema._grammar_takes_pattern(pattern))
                self.assertEqual(matcher.validate_grammar.call_count, checks)
