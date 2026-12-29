"""What the output grammar enforces of a JSON Schema, and validation against that with
bounded regular expressions and work."""

import copy
import json
import math
import threading
import time
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache

import attrs
import regex
from jsonschema import ValidationError, validators
from jsonschema.exceptions import SchemaError, _WrappedReferencingError
from llguidance import LLMatcher, LLTokenizer
from referencing import Registry
from referencing.exceptions import NoSuchResource, Unresolvable
from referencing.jsonschema import specification_with
from regex import _regex_core
from rpds import HashTrieSet

from .errors import APIError
from .lru import LRUCache, memoized


class SchemaEvaluationError(Exception):
    """A validator could not evaluate an already accepted schema."""


# The processor seconds an answer's pattern matches may take in all: each match is
# bounded, but their number grows as patterns times keys.
MATCHING_SECONDS = 10.0


class _Validation(threading.local):
    # Whether a $ref's target accepts a value, by the ids of both and the dialect.
    verdicts = None
    # How many of the evaluations under way want only a verdict.
    verdicts_only = 0
    # The processor seconds left for matching patterns.
    matching = math.inf


_validation = _Validation()


def _matches(pattern, value):
    started = time.thread_time()
    try:
        found = regex.search(pattern, value, timeout=0.05, concurrent=True)
    except TimeoutError:
        raise SchemaEvaluationError(
            "schema pattern exceeded its evaluation time limit"
        ) from None
    except regex.error:
        raise SchemaEvaluationError("schema pattern could not be evaluated") from None
    _validation.matching -= time.thread_time() - started
    if _validation.matching < 0:
        raise SchemaEvaluationError(
            "schema patterns exceeded their matching time limit"
        )
    return found is not None


# Compiling writes out counted repeats, nested ones multiplied, under no time limit:
# the most items a schema's patterns may write out beyond what they spell.
MAX_PATTERN_REPETITIONS = 10_000


def _regex_parse(pattern):
    """The parse of `pattern`, and the groups the regex module compiles again."""
    flags = 0
    while True:
        source = _regex_core.Source(pattern)
        info = _regex_core.Info(flags, source.char_type)
        info.guess_encoding = regex.UNICODE
        source.ignore_space = bool(info.flags & regex.VERBOSE)
        try:
            parsed = _regex_core._parse_pattern(source, info)
            break
        except _regex_core._UnscopedFlagSet:
            # The pattern turns on a global flag: it is parsed again with it.
            flags = info.global_flags
    if not source.at_end():
        raise regex.error("unbalanced parenthesis")
    parsed.fix_groups(pattern, bool(info.flags & regex.REVERSE), False)
    _regex_core._check_group_features(info, parsed)
    return parsed, [group for group, _, _ in info.additional_groups]


def _repetitions(pattern):
    """The items compiling `pattern` writes out beyond its own, up to the bound."""
    try:
        parsed, copies = _regex_parse(pattern)
    except (regex.error, KeyError):
        # KeyError: a pattern that turns on both V0 and V1.
        return 0
    except RecursionError:
        raise APIError(400, f"schema pattern {pattern!r} nests too deep") from None
    repetitions = 0
    # A copy spells nothing.
    pending = [(parsed, 1, 1)] + [(copy, 1, 0) for copy in copies]
    # Each node of a copy or a repeat adds at least one, so the walk ends in bounds.
    while pending and repetitions <= MAX_PATTERN_REPETITIONS:
        node, times, spelled = pending.pop()
        folding = getattr(node, "case_flags", 0) & _regex_core.FULLIGNORECASE
        if folding == _regex_core.FULLIGNORECASE:
            raise APIError(400, f"schema pattern {pattern!r} folds case fully")
        repetitions += times - spelled
        if isinstance(node, _regex_core.Grapheme):
            repetitions += 5 * times
        # Lazy and possessive repeats are greedy ones' subclasses.
        if isinstance(node, _regex_core.GreedyRepeat) and node.min_count:
            times *= node.min_count + 1
        for value in vars(node).values():
            for child in value if isinstance(value, (list, tuple)) else (value,):
                if isinstance(child, _regex_core.RegexBase):
                    pending.append((child, times, spelled))
    return repetitions


def _pattern(validator, pattern, instance, schema):
    if validator.is_type(instance, "string") and not _matches(pattern, instance):
        yield ValidationError("string does not match its pattern")


def _pattern_properties(validator, patterns, instance, schema):
    if validator.is_type(instance, "object"):
        for pattern, subschema in patterns.items():
            for key, value in instance.items():
                if _matches(pattern, key):
                    yield from validator.descend(
                        value, subschema, path=key, schema_path=pattern
                    )


def _additional_properties(validator, additional, instance, schema):
    if validator.is_type(instance, "object"):
        properties = schema.get("properties", {})
        patterns = schema.get("patternProperties", {})
        for key, value in instance.items():
            if key not in properties and not any(
                _matches(pattern, key) for pattern in patterns
            ):
                if additional is False:
                    yield ValidationError(
                        "additional property is not allowed", path=[key]
                    )
                elif isinstance(additional, dict):
                    yield from validator.descend(value, additional, path=key)


# Chained $refs can evaluate one schema on one value exponentially often: keep each
# verdict, by ids that hold through the validation, and evaluate again only for errors.
def _ref(validator, ref, instance, schema):
    try:
        resolved = validator._resolver.lookup(ref)
    except Unresolvable as error:
        # As jsonschema raises it.
        raise _WrappedReferencingError(error) from error
    target = resolved.contents
    if (
        isinstance(target, dict)
        and "$dynamicAnchor" in target
        and target["$dynamicAnchor"] == ref.partition("#")[2]
    ):
        return
    errors = validator.descend(instance, target, resolver=resolved.resolver)
    if _validation.verdicts is None:
        yield from errors
        return
    verdicts = _validation.verdicts[id(target), type(validator)]
    verdict = verdicts.get(id(instance))
    if verdict:
        return
    if verdict is False and _validation.verdicts_only:
        yield ValidationError(f"{ref!r} rejects the value")
        return
    for error in errors:
        verdicts[id(instance)] = False
        yield error
    verdicts.setdefault(id(instance), True)


# Wants only verdicts, where jsonschema's anyOf keeps each failing branch's errors.
def _any_of(validator, any_of, instance, schema):
    _validation.verdicts_only += 1
    try:
        for subschema in any_of:
            if next(validator.descend(instance, subschema), None) is None:
                return
    finally:
        _validation.verdicts_only -= 1
    yield ValidationError(f"{instance!r} is not valid under any of the given schemas")


# Keywords that jsonschema asserts and the output grammar drops or ignores, each with the
# values that ask nothing. Draft 3's are not among them: no grammar takes a draft 3 schema.
UNENFORCED_KEYWORDS = {
    "not": (),
    # With its then and else.
    "if": (),
    "dependentSchemas": ({},),
    "dependentRequired": ({},),
    "dependencies": ({},),
    "propertyNames": (True, {}),
    "unevaluatedProperties": (True, {}),
    "unevaluatedItems": (True, {}),
    # With its minContains and maxContains.
    "contains": (),
    "uniqueItems": (False,),
    "$dynamicRef": (),
    "$recursiveRef": (),
}
# The grammar compiler expands these keywords into work proportional to their values, so
# a huge bound would exhaust memory. Larger bounds are left out of the grammar.
GRAMMAR_BOUND_KEYWORDS = ("minItems", "maxItems", "multipleOf")
MAX_GRAMMAR_BOUND = 256

# Checking a pattern compiles a grammar, and a client sends the same schemas every turn.
_BYTE_TOKENIZER = LLTokenizer("byte")
_pattern_checks_lock = threading.Lock()
_pattern_checks = LRUCache(8 * 1024 * 1024)


def _grammar_takes_pattern(pattern):
    """Whether the grammar compiler takes a JSON Schema `pattern`: it rejects
    look-around, word boundaries and backreferences."""

    def check():
        string = json.dumps({"type": "string", "pattern": pattern})
        grammar = f"%llguidance {{}}\nstart: %json {string}\n"
        # The matcher returns the compiler's panics as errors; validate_grammar raises them.
        matcher = LLMatcher(_BYTE_TOKENIZER, grammar, log_level=0)
        # The escapes are ASCII, so the length bounds the pattern's bytes.
        return not matcher.is_error(), len(string)

    return memoized(_pattern_checks, _pattern_checks_lock, pattern, check)


def grammar_enforces(keyword, value):
    """Whether the output grammar holds an answer to `keyword` where a schema gives it
    `value`. An answer is checked only against what it is held to."""
    if keyword in GRAMMAR_BOUND_KEYWORDS:
        return not isinstance(value, (int, float)) or value <= MAX_GRAMMAR_BOUND
    if keyword == "pattern":
        return not isinstance(value, str) or _grammar_takes_pattern(value)
    return keyword not in UNENFORCED_KEYWORDS


def _where_enforced(keyword, check):
    """`check`, but lets be what the grammar does not enforce of `keyword`."""

    def enforced(validator, value, instance, schema):
        if grammar_enforces(keyword, value):
            return check(validator, value, instance, schema)

    return enforced


def _multiple_of(validator, step, instance, schema):
    # In decimals, as the grammar holds it: 19.99 / 0.01 is not whole in binary.
    if not validator.is_type(instance, "number"):
        return
    if isinstance(step, float):
        failed = Fraction(repr(instance)) % Fraction(repr(step))
    else:
        failed = instance % step
    if failed:
        yield ValidationError(f"{instance!r} is not a multiple of {step}")


_CHECKS = {
    "$ref": _ref,
    "pattern": _pattern,
    "patternProperties": _pattern_properties,
    "additionalProperties": _additional_properties,
    "anyOf": _any_of,
    # As the grammar reads it, which only accepts more.
    "oneOf": _any_of,
    "multipleOf": _multiple_of,
}


def json_objects(value):
    """Yield every object in a JSON document."""
    pending = [value]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            yield value
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


# Keywords that hold schemas by name, and those that hold one or a list. `dependencies`,
# and draft 3's `type` and `disallow`, may hold names beside them.
_SCHEMA_MAP_KEYWORDS = {
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
    "dependencies",
}
_SCHEMA_KEYWORDS = {
    "items",
    "prefixItems",
    "additionalItems",
    "contains",
    "additionalProperties",
    "unevaluatedItems",
    "unevaluatedProperties",
    "propertyNames",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "contentSchema",
    "extends",
    "type",
    "disallow",
}


def _schemas_in(keyword, value):
    """The objects that are schemas in what a schema gives `keyword`, each after the steps
    to it."""
    if keyword in _SCHEMA_KEYWORDS and isinstance(value, dict):
        return [((keyword,), value)]
    if keyword in _SCHEMA_KEYWORDS and isinstance(value, list):
        children = enumerate(value)
    elif keyword in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
        children = value.items()
    else:
        return []
    return [
        ((keyword, step), child) for step, child in children if isinstance(child, dict)
    ]


def schema_nodes(schema, path=()):
    """Yield `schema` and every schema nested under it that is an object, in order, each
    after its path; never names or literal data."""
    if isinstance(schema, dict):
        yield path, schema
        for keyword, value in schema.items():
            for steps, child in _schemas_in(keyword, value):
                yield from schema_nodes(child, path + steps)


def subschemas(schema):
    """The schemas of schema_nodes() without their paths."""
    return (node for _, node in schema_nodes(schema))


# What referencing raises where a $ref reaches nothing or a malformed object.
_UNREACHABLE = (Unresolvable, NoSuchResource, AttributeError, TypeError, ValueError)


def _reached_patterns(schema, resolver, dialect):
    """Yield the patterns a validator of `schema` can match, and some it cannot."""
    # A lookup from an uncrawled registry crawls the whole document. Crawl once, and
    # look each $ref up in both registries, as validation may use either.
    uncrawled = attrs.evolve(resolver._registry, uncrawled=HashTrieSet())
    try:
        crawled = resolver._registry.crawl()
    except _UNREACHABLE:
        crawled = uncrawled
    walked = set()
    # The root may be a boolean schema, which holds no pattern.
    pending = [(schema, resolver, dialect)] if isinstance(schema, dict) else []
    while pending:
        schema, resolver, dialect = pending.pop()
        if isinstance(schema.get("$schema"), str):
            dialect = validators.validator_for(schema, default=dialect)
        key = id(schema), resolver._base_uri, dialect
        if key in walked:
            continue
        walked.add(key)
        keywords = dialect.VALIDATORS
        specification = specification_with(dialect.ID_OF(dialect.META_SCHEMA))
        for keyword, value in schema.items():
            # Validation evaluates no keyword the dialect lacks or the grammar drops.
            if keyword not in keywords or not grammar_enforces(keyword, value):
                continue
            if keyword == "pattern" and isinstance(value, str):
                yield value
            elif keyword == "patternProperties" and isinstance(value, (dict, list)):
                # additionalProperties matches a key to each pattern it lists.
                yield from (pattern for pattern in value if isinstance(pattern, str))
            elif keyword == "$ref" and isinstance(value, str):
                for registry in (uncrawled, crawled):
                    lookup = attrs.evolve(resolver, registry=registry).lookup
                    try:
                        resolved = lookup(value)
                    except _UNREACHABLE:
                        continue
                    if isinstance(resolved.contents, dict):
                        pending.append((resolved.contents, resolved.resolver, dialect))
            for _, child in _schemas_in(keyword, value):
                try:
                    entered = resolver.in_subresource(
                        specification.create_resource(child)
                    )
                except _UNREACHABLE:
                    continue
                pending.append((child, entered, dialect))


@lru_cache(maxsize=8)
def _bounded_class(base):
    checks = base.VALIDATORS | _CHECKS
    bounded = validators.extend(
        base,
        {
            keyword: _where_enforced(keyword, checks[keyword])
            for keyword in base.VALIDATORS
        },
    )
    validate, evolve = bounded.validate, bounded.evolve

    def bounded_validate(self, instance):
        _validation.verdicts = defaultdict(dict)
        _validation.matching = MATCHING_SECONDS
        try:
            validate(self, instance)
        finally:
            _validation.verdicts = None
            _validation.matching = math.inf

    # evolve takes the unbounded class a $schema names, which a reference can reach.
    def bounded_evolve(self, **changes):
        schema = changes.get("schema")
        if isinstance(schema, dict) and "$schema" in schema:
            dialect = base
            if isinstance(schema["$schema"], str):
                dialect = validators.validator_for(schema, default=base)
            changes["schema"] = {k: v for k, v in schema.items() if k != "$schema"}
            if dialect is not base:
                for field in attrs.fields(bounded):
                    if field.init and field.alias not in changes:
                        changes[field.alias] = getattr(self, field.name)
                return _bounded_class(dialect)(**changes)
        return evolve(self, **changes)

    bounded.validate = bounded_validate
    bounded.evolve = bounded_evolve
    return bounded


_validator_cache_lock = threading.Lock()
_validator_cache = LRUCache(8 * 1024 * 1024, capacity=256)
# Empty: callers refuse remote references, so a schema refers only to itself.
_REGISTRY = Registry()
# True, or why the schema of a source is invalid.
_checked_schemas_lock = threading.Lock()
_checked_schemas = LRUCache(8 * 1024 * 1024, capacity=1024)


def check_schema(schema):
    """Raise SchemaError unless `schema` is valid in the dialect it declares."""
    # json.dumps uses ASCII escapes, so character count equals source bytes.
    key = json.dumps(schema, sort_keys=True)

    def check():
        try:
            validators.validator_for(schema).check_schema(schema)
        except SchemaError as error:
            return error.message, len(key)
        return True, len(key)

    outcome = memoized(_checked_schemas, _checked_schemas_lock, key, check)
    if outcome is not True:
        raise SchemaError(outcome)


def build_validator(schema):
    # json.dumps uses ASCII escapes, so character count equals source bytes.
    key = json.dumps(schema, sort_keys=True)
    return memoized(
        _validator_cache,
        _validator_cache_lock,
        key,
        lambda: (_validator(schema), len(key)),
    )


def _validator(schema):
    """A validator with bounded patterns; SchemaError or APIError for a bad schema."""
    base = validators.validator_for(schema)
    base.check_schema(schema)
    validated = copy.deepcopy(schema)
    for node in subschemas(validated):
        # Without $schema, evolve keeps the bounded class at a local reference.
        if "$schema" in node:
            if validators.validator_for(node) is not base:
                raise APIError(400, "mixed schema dialects are not supported")
            node.pop("$schema")
        # A reference lookup can fail on the lists of names beside the schemas in it.
        if isinstance(dependencies := node.get("dependencies"), dict):
            node["dependencies"] = {
                name: child
                for name, child in dependencies.items()
                if not isinstance(child, list)
            }
    validator = _bounded_class(base)(validated, registry=_REGISTRY)
    # Validation compiles each distinct pattern once.
    patterns = dict.fromkeys(_reached_patterns(validated, validator._resolver, base))
    repetitions = 0
    for pattern in patterns:
        repetitions += _repetitions(pattern)
        if repetitions > MAX_PATTERN_REPETITIONS:
            raise APIError(
                400,
                f"schema patterns repeat more than {MAX_PATTERN_REPETITIONS} items in all",
            )
    return validator
