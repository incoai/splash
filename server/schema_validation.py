"""JSON Schema validation with bounded regular expressions and work."""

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
from jsonschema.exceptions import (
    SchemaError,
    UndefinedTypeCheck,
    _WrappedReferencingError,
)
from referencing import Registry
from referencing.exceptions import NoSuchResource, Unresolvable
from referencing.jsonschema import specification_with
from regex import _regex_core
from rpds import HashTrieSet

from .errors import APIError
from .lru import LRUCache, memoized


class SchemaEvaluationError(Exception):
    """A validator could not evaluate an already accepted schema."""


# patternProperties matches every key of an object to every pattern, and
# additionalProperties each key not in properties, each match for up to
# 50 ms: ten patterns that take about 26 ms to miss each of twenty keys take
# 5 s, and the time grows as patterns times keys. An answer's matches may
# take this much of its thread's processor time in all. A match takes
# microseconds: on an M5 Pro, an answer of 100,000 keys under one pattern,
# 1.98 MB, spends 0.5 s matching, and 0.9 s on the efficiency cores.
MATCHING_SECONDS = 10.0


class _Validation(threading.local):
    """What the validation this thread runs knows."""

    # Whether the schema a $ref reaches accepts a value: by the schema's id
    # and the dialect, then by the value's id. None outside a validation.
    verdicts = None
    # How many of the evaluations under way want only a verdict.
    verdicts_only = 0
    # The processor time left for matching patterns.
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


# The regex module compiles a counted repeat by writing out what it repeats
# once more than the repeat's minimum count, or once if that is zero, and
# no time limit covers compiling: 'a{1000000}' takes about 265 MiB. Nested
# repeats multiply: twenty groups nested under '+' take 660 MiB, each level
# doubling it. A schema's patterns may write out at most this many items of
# the regex module's parse (characters, classes and their members, groups
# and their branches) more than they spell: 'x|a{10000}' compiles in under a
# millisecond, within 3 MB.
MAX_PATTERN_REPETITIONS = 10_000


def _regex_parse(pattern):
    """`pattern` as the regex module parses it to compile it, and the groups
    it compiles again: a call reaching a group in a direction or fuzziness
    other than its own compiles a copy of it for each."""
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
    """How many items of the regex module's parse of `pattern` it writes out
    compiling it more than the pattern spells, counted until they pass
    MAX_PATTERN_REPETITIONS: each as many times as the repeats around it
    multiply to, those of each group it compiles again once more, and for
    each \\X, which it compiles to six, five more. 0 if the regex module
    cannot parse the pattern, as it then compiles nothing of it. One nested
    deeper than its parser recurses here is refused, as the regex module may
    compile it on a shallower stack. So is one that turns on full case
    folding, under which a class compiles to a branch of every character it
    holds that folds to several: (?fi)[ß-ﬀ] takes 35 KB."""
    try:
        parsed, copies = _regex_parse(pattern)
    except (regex.error, KeyError):
        # The regex module raises KeyError for a pattern that turns on both
        # V0 and V1.
        return 0
    except RecursionError:
        raise APIError(400, f"schema pattern {pattern!r} nests too deep") from None
    repetitions = 0
    # A copy spells nothing.
    pending = [(parsed, 1, 1)] + [(copy, 1, 0) for copy in copies]
    # Each node of a copy, and each a repeat writes out again, adds at least
    # one, so the walk ends within the pattern's size and the bound: 300
    # nested groups, each called from a look-behind and under a fuzzy match,
    # are 600 copies of what the innermost holds.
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


# A subschema is evaluated on a value each time an applicator or a $ref
# reaches it, and a $ref, the only reference the grammar enforces, can reach
# one from two places at every link of a chain: an allOf whose two branches
# each refer to the next link evaluates the last link 2^links times, hours at
# 30 links, and an anyOf whose first branch fails only after evaluating a
# property evaluates the property's value twice, and that value's own
# property four times: twice as often at each level of the answer. A
# validation remembers whether the schema a $ref reaches accepts each value,
# by ids the schema and the answer hold through the validation and by the
# dialect the $ref is read in, which reads the schema too unless it names
# another. Not by the dynamic scope: links that each pass through an $id of
# their own under a keyword no schema has would each be reached in a scope
# for every path to it. referencing resolves in that scope a name a
# $dynamicAnchor declares, for a $ref as for a $dynamicRef, and such a $ref
# is let be as $dynamicRef is (LET_BE), so that no verdict depends on the
# scope. It evaluates the schema on the value again only for its error: where
# only a verdict is wanted a placeholder serves, and elsewhere the error ends
# the validation, save under a draft 3 type list of schemas, which keeps its
# members' errors and which the grammar refuses.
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


# jsonschema's anyOf runs each failing branch to its end and keeps its
# errors, for a context nothing here reads: this wants only each verdict.
def _any_of(validator, any_of, instance, schema):
    _validation.verdicts_only += 1
    try:
        for subschema in any_of:
            if next(validator.descend(instance, subschema), None) is None:
                return
    finally:
        _validation.verdicts_only -= 1
    yield ValidationError(f"{instance!r} is not valid under any of the given schemas")


# Keywords the grammar does not enforce, let be as the grammar lets them be.
# At every schema position strict mode refuses each that asks anything, and a
# best-effort validator leaves it out (unenforced_keywords), yet a reference
# can reach one under a keyword no schema has, as {"$ref": "#/x", "x":
# {"uniqueItems": true}} does. There jsonschema's checks of the first five
# can take far longer than the rest of a validation: unevaluatedProperties
# and unevaluatedItems find the members the rest of the schema evaluates,
# following each reference again wherever the schema reaches it, even when
# true; $dynamicRef and $recursiveRef follow references without the
# verdicts; uniqueItems compares each item with each other. Letting one of
# them be makes its schema accept more, and so makes the rest, and oneOf's at
# most one branch, accept less, as they fail a value for a subschema's
# accepting it: under them it would fail answers jsonschema validates. With
# them let be too, and oneOf read as anyOf, as the grammar reads it, every
# keyword left accepts more where its subschemas do, and letting a keyword be
# fails no answer jsonschema validates.
LET_BE = (
    "unevaluatedProperties",
    "unevaluatedItems",
    "$dynamicRef",
    "$recursiveRef",
    "uniqueItems",
    "not",
    # With its then and else.
    "if",
    # With its minContains and maxContains.
    "contains",
    "disallow",
)


def _let_be(validator, value, instance, schema):
    return ()


def _multiple_of(validator, step, instance, schema):
    # The grammar holds a number to a decimal step exactly, and 19.99 / 0.01
    # is 1998.9999999999998 in binary floating point: with a float step,
    # compare the decimals the shortest text of each number spells.
    if not validator.is_type(instance, "number"):
        return
    if isinstance(step, float):
        failed = Fraction(repr(instance)) % Fraction(repr(step))
    else:
        failed = instance % step
    if failed:
        yield ValidationError(f"{instance!r} is not a multiple of {step}")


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


# JSON Schema keywords whose values are schemas: maps from names to schemas,
# then single schemas or lists of schemas. ``dependencies`` holds a schema or
# a list of property names per entry and is told apart by shape. Draft 3's
# ``type`` and ``disallow`` lists may hold schemas beside type names.
SCHEMA_MAP_KEYWORDS = {
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
}
SUBSCHEMA_KEYWORDS = {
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
}


def _schemas_in(keyword, value):
    """The schemas `value` holds as the value of `keyword`."""
    if keyword in SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
        return value.values()
    if keyword == "dependencies" and isinstance(value, dict):
        return [child for child in value.values() if not isinstance(child, list)]
    if keyword in SUBSCHEMA_KEYWORDS:
        return value if isinstance(value, list) else (value,)
    if keyword in ("type", "disallow") and isinstance(value, list):
        return [child for child in value if isinstance(child, dict)]
    return ()


def subschemas(schema):
    """Yield ``schema`` and, depth first, every schema nested under it.

    Only schema positions are visited, so property names and literal const,
    enum, default and examples data are never mistaken for schemas.
    """
    yield schema
    if not isinstance(schema, dict):
        return
    for key, item in schema.items():
        for child in _schemas_in(key, item):
            yield from subschemas(child)


# What referencing raises where an object a $ref reaches under another key
# is malformed: for a reference to nothing, a pointer into a list by a name
# or into a number, or an $id that is not a string or no URI it can join;
# and for a $ref to a name a $dynamicAnchor declares, in a dynamic scope that
# holds such an object's $id, which no crawl registers. Validation raises it
# there too, and goes no further.
_UNREACHABLE = (Unresolvable, NoSuchResource, AttributeError, TypeError, ValueError)


def _reached_patterns(schema, resolver, dialect):
    """Yield the patterns a validator of `schema` in `dialect` can match an
    answer's strings to: those of each schema it can evaluate, and some it
    cannot. It enters a subschema as descend does and follows a $ref as _ref
    does, reading each schema in the dialect bounded_evolve reads it in; what
    enters one otherwise, or resolves in the dynamic scope, it lets be
    (LET_BE). It also walks the siblings of a $ref, which drafts 3 to 7
    ignore, the target of a $ref to a name a $dynamicAnchor declares, which
    _ref lets be, and, where two resources share a URI, what a $ref finds
    under it both before referencing crawls the document and after. A $ref
    resolves against the base URI the $ids around it set, so a schema is
    walked once for each base it is reached with."""
    # referencing crawls the whole document on each lookup of an anchor or an
    # $id from a resolver whose registry it has not crawled, as validation's
    # are until one crawls it: the walk, which looks up every $ref, crawls
    # once. Each of validation's lookups finds what the registry not crawled
    # holds or what the one crawled holds, so the walk looks each $ref up in
    # both, with nothing left to crawl in the first. They hold different
    # resources under one URI only where a resource takes the URI of the root
    # or of a meta-schema. Where crawling raises, as where an $id is no URI it
    # can join, each of validation's lookups that would crawl raises too, and
    # the walk's find nothing.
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
        keywords = _bounded_class(dialect).VALIDATORS
        specification = specification_with(dialect.ID_OF(dialect.META_SCHEMA))
        for keyword, value in schema.items():
            # Validation evaluates no keyword the dialect lacks or lets be.
            if keywords.get(keyword, _let_be) is _let_be:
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
            for child in _schemas_in(keyword, value):
                if not isinstance(child, dict):
                    continue
                try:
                    entered = resolver.in_subresource(
                        specification.create_resource(child)
                    )
                except _UNREACHABLE:
                    continue
                pending.append((child, entered, dialect))


def _known_type(base, name):
    try:
        base.TYPE_CHECKER.is_type(None, name)
    except UndefinedTypeCheck:
        return False
    return True


@lru_cache(maxsize=8)
def _bounded_class(base):
    keywords = {
        "$ref": _ref,
        "pattern": _pattern,
        "patternProperties": _pattern_properties,
        "additionalProperties": _additional_properties,
    } | dict.fromkeys(LET_BE, _let_be)
    # Draft 3 has neither. oneOf is read as anyOf (LET_BE).
    if "anyOf" in base.VALIDATORS:
        keywords |= {"anyOf": _any_of, "oneOf": _any_of}
    # Draft 3 has divisibleBy instead, which the grammar does not enforce.
    if "multipleOf" in base.VALIDATORS:
        keywords["multipleOf"] = _multiple_of
    bounded = validators.extend(base, keywords)
    validate, evolve = bounded.validate, bounded.evolve

    def bounded_validate(self, instance):
        _validation.verdicts = defaultdict(dict)
        _validation.matching = MATCHING_SECONDS
        try:
            validate(self, instance)
        finally:
            _validation.verdicts = None
            _validation.matching = math.inf

    # evolve validates a schema with the standard class its $schema names. A
    # reference can reach a declaration under any keyword, not only at the
    # positions build_validator removes them from: keep its dialect, bounded.
    def bounded_evolve(self, **changes):
        schema = changes.get("schema")
        if isinstance(schema, dict) and "$schema" in schema:
            dialect = base
            if isinstance(schema["$schema"], str):
                dialect = validators.validator_for(schema, default=base)
            changes["schema"] = {k: v for k, v in schema.items() if k != "$schema"}
            if dialect is not base:
                # As evolve builds its class, with the dialect's bounded one.
                for field in attrs.fields(bounded):
                    if field.init and field.alias not in changes:
                        changes[field.alias] = getattr(self, field.name)
                return _bounded_class(dialect)(**changes)
        return evolve(self, **changes)

    bounded.validate = bounded_validate
    bounded.evolve = bounded_evolve
    return bounded


# The validators build_validator has built, by their schemas' sources.
_validator_cache_lock = threading.Lock()
_validator_cache = LRUCache(8 * 1024 * 1024, capacity=256)
# Empty: callers refuse remote references, so a schema refers only to itself.
_REGISTRY = Registry()
# The outcome of each schema check_schema has checked, by its source, apart
# from the validators response formats keep: True, or why it is invalid.
_checked_schemas_lock = threading.Lock()
_checked_schemas = LRUCache(8 * 1024 * 1024, capacity=1024)


def check_schema(schema):
    """Raise SchemaError unless `schema` is valid in the dialect it declares.

    A strict tool's schema needs no other check, as its calls are not
    validated, and a client sends its tools on every turn, so each outcome is
    kept."""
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
    # check_schema walks the whole JSON Schema meta-schema; a response_format
    # schema is the same on every turn of a conversation, so cache the built
    # validator instead of re-validating and rebuilding it.
    # json.dumps uses ASCII escapes, so character count equals source bytes.
    key = json.dumps(schema, sort_keys=True)
    return memoized(
        _validator_cache,
        _validator_cache_lock,
        key,
        lambda: (_validator(schema), len(key)),
    )


def _validator(schema):
    """A validator of `schema` whose regular expressions are bounded, refusing
    a schema that breaks its dialect (SchemaError) or that it could not
    evaluate (APIError)."""
    base = validators.validator_for(schema)
    base.check_schema(schema)
    # Draft 3 accepts any type name, and validation fails on one the dialect
    # does not define with an error that is not a validation error.
    for node in subschemas(schema):
        if not isinstance(node, dict):
            continue
        for keyword in ("type", "disallow"):
            names = node.get(keyword)
            for name in names if isinstance(names, list) else (names,):
                if isinstance(name, str) and not _known_type(base, name):
                    raise APIError(400, f"unknown schema type: {name}")
    # jsonschema matches patternProperties with the unbounded standard-library
    # engine to find the properties unevaluatedProperties applies to. A
    # reference can reach any object, so one document cannot use both.
    keywords = {key for node in json_objects(schema) for key in node}
    if {"patternProperties", "unevaluatedProperties"} <= keywords:
        raise APIError(
            400, "unevaluatedProperties with patternProperties is not supported"
        )
    validated = copy.deepcopy(schema)
    # A document uses one dialect. Removing identical declarations prevents
    # jsonschema.evolve from replacing the bounded class at a local reference.
    for node in subschemas(validated):
        if isinstance(node, dict) and "$schema" in node:
            if validators.validator_for(node) is not base:
                raise APIError(400, "mixed schema dialects are not supported")
            node.pop("$schema")
    validator = _bounded_class(base)(validated, registry=_REGISTRY)
    # Validation compiles each pattern it reaches with the regex module, which
    # writes out its counted repeats, and each distinct one once. The count
    # stops past the bound, as each pattern's does.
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
