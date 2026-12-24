"""Tool and response-format schema normalization and llguidance grammars."""

from __future__ import annotations

import copy
import json
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple
from urllib.parse import unquote

from jsonschema import validators
from jsonschema.exceptions import SchemaError
from llguidance import LLMatcher

from .errors import APIError
from .lru import LRUCache, memoized
from .schema_validation import (
    SCHEMA_MAP_KEYWORDS,
    SUBSCHEMA_KEYWORDS,
    build_validator,
    check_schema,
    json_objects,
    subschemas,
)

# A function's or parameter's name is at most this long, and reading strips
# this space around it, so a name the grammars write neither starts nor ends
# with it.
MAX_NAME_LENGTH = 256
NAME_SPACE = " \t\n\r"
TAG_NAME_RULE = (
    f"1 to {MAX_NAME_LENGTH} characters in NFC, without <, >, line breaks, "
    "lone surrogates or surrounding whitespace"
)


def is_tag_name(name):
    """Whether `name` reads back as written from a call's tags, where a
    function's name and a strict tool's parameter's are written. A tokenizer
    may normalize text to NFC, as Qwen's does, and none spells a lone
    surrogate."""
    return (
        isinstance(name, str)
        and 0 < len(name) <= MAX_NAME_LENGTH
        and name == name.strip(NAME_SPACE)
        and not any(character in name for character in "<>\n\r")
        and not any("\ud800" <= character <= "\udfff" for character in name)
        and unicodedata.is_normalized("NFC", name)
    )


# Schemas are read recursively, by jsonschema and by this module, several
# stack frames a level, and arrays nested twice this deep would exhaust the
# interpreter's stack: a schema nests objects and arrays at most this deep.
MAX_SCHEMA_DEPTH = 64

# Framing projects each tool's fields through schema composition, and for a
# strict tool's grammar copies the root schema into every field that refers
# to it. Pathological schemas make that quadratic or exponential in their
# size, so framing may produce about this many bytes of schemas: for a
# request's strict tools, whose grammars are built together, and as much for
# its other tools, which are framed for their parameters' types alone.
MAX_FRAMED_SCHEMA_BYTES = 16 * 1024 * 1024


class ResponsesTool(NamedTuple):
    """How a Responses request names a tool the model sees, which sees a
    namespaced one by an alias of its namespace and name."""

    # Its namespace, None at the top level, and its name there.
    namespace: str | None
    name: str
    # Whether it is custom: the model writes its input as the one string
    # argument of the function it sees.
    custom: bool


@dataclass(frozen=True, kw_only=True)
class ToolPolicy:
    """How a request's tool calls are generated and read."""

    # The declared parameter schema of each tool a call may name; None for a
    # tool whose schema cannot be read, which only describes it to the model.
    schemas: dict
    required: bool
    parallel: bool
    # The strict tools, whose arguments are generated to their schemas.
    strict: frozenset
    # Whether the request asks for a grammar: under a required or named
    # choice, with parallel_tool_calls false, beside a strict tool, and under
    # tool_choice none, whose grammar lets no call start.
    constrained: bool
    # A Responses request's tools by the name the model sees each by: how
    # the request names it (ResponsesTool). Empty for another API's.
    responses_tools: dict[str, ResponsesTool] = field(default_factory=dict)
    # The name of every tool the request declares, whatever its choice lets
    # a call name, under which the output's calls of one are returned
    # (declared_name). None for those of schemas.
    declared: frozenset | None = None

    @property
    def names(self):
        """The tools the request declares."""
        return frozenset(self.schemas) if self.declared is None else self.declared

    @cached_property
    def _names_by_case(self):
        names = {}
        for name in self.names:
            names.setdefault(name.casefold(), []).append(name)
        return names

    def declared_name(self, name):
        """The declared tool a call's `name` names: that tool, or the one
        declared tool it matches whatever its case, as a model may write a
        name (Flint writes Bash as bash); None where it matches none, or
        several."""
        if name in self.names:
            return name
        matches = self._names_by_case.get(name.casefold(), ())
        return matches[0] if len(matches) == 1 else None

    @cached_property
    def argument_schemas(self):
        """The arguments of each strict tool, framed as its grammar generates
        them. The grammars are built together, so one budget bounds them."""
        budget = [MAX_FRAMED_SCHEMA_BYTES]
        return {
            name: tool_argument_schema(_strict_tool_schema(schema), budget)
            for name, schema in self.schemas.items()
            if name in self.strict
        }


def offers_calls(policy):
    """Whether output under `policy`, a request's (None without tools), may
    call a tool: tools are offered under a choice other than none."""
    return policy is not None and bool(policy.schemas)


class ParameterTypes:
    """The JSON types by which the values of a request's tool calls convert,
    read by the output projector as a call first names a tool, and kept for
    its later calls: those of each parameter the tool declares, and those of
    any other; None where its schema constrains no type, as for a tool that
    was not offered. A strict tool's are those its grammar generates; any
    other's are read against its schema as framed within the non-strict
    tools' budget. A tool whose schema cannot be read or framed declares
    none, as does one whose local references chain deeper than the
    interpreter's stack can follow, which _check_depth does not see: a call
    is read after its request was prepared, where nothing can be refused."""

    def __init__(self, policy):
        self._policy = policy
        # The types of each tool a call has named, and what the budget of the
        # tools that are not strict has left as calls name them.
        self._types = {}
        self._budget = [MAX_FRAMED_SCHEMA_BYTES]

    def of(self, name):
        """The types of tool `name`'s parameters, and those of any other."""
        if name not in self._types:
            self._types[name] = self._read(name)
        return self._types[name]

    def _read(self, name):
        policy = self._policy
        try:
            if name in policy.strict:
                shape = policy.argument_schemas[name]

                def read(value):
                    # A framed value is a schema of its own.
                    return schema_types(value, value)

            else:
                schema = _json_type_names(policy.schemas.get(name))
                if schema is None:
                    return {}, None
                shape = _argument_shape(schema, self._budget)
                read = _type_reader(schema)
            return (
                {
                    parameter: read(value)
                    for parameter, value in shape["properties"].items()
                },
                read(shape["additionalProperties"]),
            )
        except (APIError, RecursionError):
            return {}, None


def _check_depth(schema, invalid):
    """Refuse `schema`, as `invalid` names it, if it nests deeper than
    MAX_SCHEMA_DEPTH. Read without recursion, before anything recurses."""
    pending = [(schema, 1)]
    while pending:
        value, depth = pending.pop()
        if isinstance(value, (dict, list)):
            if depth > MAX_SCHEMA_DEPTH:
                raise APIError(
                    400, f"{invalid}: nested more than {MAX_SCHEMA_DEPTH} levels deep"
                )
            children = value.values() if isinstance(value, dict) else value
            pending.extend((child, depth + 1) for child in children)


def _remote_ref(schema):
    for node in subschemas(schema):
        if isinstance(node, dict):
            if "$schema" in node and not isinstance(node["$schema"], str):
                raise APIError(400, "$schema must be a string")
            for key in ("$ref", "$dynamicRef", "$recursiveRef"):
                if key not in node:
                    continue
                # Draft 4 leaves $ref unchecked, and validation fails on
                # anything but a string with an error that is not a
                # validation error.
                ref = node[key]
                if not isinstance(ref, str):
                    raise APIError(400, f"{key} must be a string")
                if not ref.startswith("#"):
                    return ref
    return None


SCHEMA_ANNOTATIONS = {
    "$comment",
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
}


# The grammar compiler expands these keywords into work proportional to their
# values: a rule per required or optional array item, a state per divisor
# residue. A tiny schema with a huge bound would exhaust memory (10^8 killed
# the server, 0501ed66), so larger bounds are left out of the grammar. Measured
# with llguidance 1.8.0 over Inkling's 200K vocabulary: one array bounded at
# 10,000 compiles in 25 ms; multipleOf 1,000 costs up to 2 ms a mask and
# 10,000 up to 5 ms; 200 arrays bounded at 256 compile in 158 ms, at 500 they
# exceed llguidance's symbol limit. 256 keeps every one of those cheap.
GRAMMAR_BOUND_KEYWORDS = ("minItems", "maxItems", "multipleOf")
MAX_GRAMMAR_BOUND = 256

# Checking a pattern compiles a grammar, and a client sends the same tools and
# output schema on every turn, so the answers for this many patterns are kept,
# within this many bytes of them, as the server's other caches of request text
# are.
PATTERN_CHECK_CACHE_SIZE = 1024
PATTERN_CHECK_CACHE_BYTES = 8 * 1024 * 1024
_pattern_checks_lock = threading.Lock()
_pattern_checks = LRUCache(PATTERN_CHECK_CACHE_BYTES, PATTERN_CHECK_CACHE_SIZE)

# The whitespace a model chooses between the tokens of constrained output, in
# JSON and around tool calls, is bounded: a model that prefers whitespace to
# every token the grammar allows next would otherwise write it until
# max_tokens, as Qwen models do, most of all under speculative decoding. 64
# characters still take pretty printing 15 levels deep at four spaces.
# Whitespace inside strings is content and unbounded. Before the output's
# first token there is none, unless reasoning comes before it, which
# whitespace sets the answer apart from (_reasoning): allowed there too,
# Qwen3.8-27B with its draft, asked for {"ok": true} without reasoning, spent
# all of a 16-token limit on whitespace and returned no JSON, and 38 tokens
# under a 64-token limit where the answer takes 10.
MAX_WHITESPACE = 64
WHITESPACE = rf"[ \t\n\r]{{0,{MAX_WHITESPACE}}}"
WHITESPACE_RULE = f"WS: /{WHITESPACE}/"


def _grammar_takes_pattern(pattern):
    """Whether the grammar compiler takes a JSON Schema ``pattern``. It keeps
    the pattern's search semantics but rejects look-around, word boundaries
    and backreferences, which a response format checks on the complete
    output."""

    def check():
        string = json.dumps({"type": "string", "pattern": pattern})
        grammar = f"%llguidance {{}}\nstart: %json {string}\n"
        # json.dumps uses ASCII escapes, so its length bounds the pattern's
        # bytes.
        return not LLMatcher.validate_grammar(grammar), len(string)

    return memoized(_pattern_checks, _pattern_checks_lock, pattern, check)


def _grammar_compatible_schema(schema):
    """The constraints of `schema` the grammar compiler takes."""
    output = copy.deepcopy(schema)
    for node in subschemas(output):
        if isinstance(node, dict):
            node.pop("propertyNames", None)
            pattern = node.pop("pattern", None)
            if isinstance(pattern, str) and _grammar_takes_pattern(pattern):
                node["pattern"] = pattern
    # A local reference can point anywhere in the document, so any object may
    # be compiled as a schema.
    for node in json_objects(output):
        for key in GRAMMAR_BOUND_KEYWORDS:
            bound = node.get(key)
            if isinstance(bound, (int, float)) and bound > MAX_GRAMMAR_BOUND:
                del node[key]
    if output is True:
        # Any value, with the whitespace between its tokens bounded.
        output = {}
    if isinstance(output, dict):
        output["x-guidance"] = {"lenient": True, "whitespace_pattern": WHITESPACE}
    return output


# Keywords the output grammar does not enforce, which jsonschema asserts in
# the dialects that define them: llguidance 1.8 compiles a schema leniently
# (x-guidance lenient) and drops those it reports as unimplemented (not,
# if/then/else, dependentSchemas, dependentRequired, dependencies,
# propertyNames, unevaluatedProperties, unevaluatedItems, contains with
# minContains and maxContains, uniqueItems, $dynamicRef, $recursiveRef), and
# ignores draft 3's extends, disallow and divisibleBy without a word. A
# strict response format holding one is refused before generation; any other
# is best effort, its answer checked only against what the grammar enforced
# (normalize_response_format). Each keyword's value that asks nothing, where
# it has one, is accepted. A strict tool's grammar leaves them out
# (_check_tool_schema).
UNENFORCED_KEYWORDS = {
    "not": None,
    "if": None,
    "dependentSchemas": ({},),
    "dependentRequired": ({},),
    "dependencies": ({},),
    "propertyNames": (True, {}),
    "unevaluatedProperties": (True, {}),
    "unevaluatedItems": (True, {}),
    "contains": None,
    "uniqueItems": (False,),
    "$dynamicRef": None,
    "$recursiveRef": None,
    "extends": ({}, []),
    "disallow": ([],),
    "divisibleBy": None,
}


def _pointer(path):
    """The JSON pointer of `path` in a schema, as a fragment."""
    return "#" + "".join(
        "/" + str(part).replace("~", "~0").replace("/", "~1") for part in path
    )


def _schema_nodes(schema, path=()):
    """Each schema of `schema`, as subschemas() visits them, with its path."""
    yield schema, path
    if not isinstance(schema, dict):
        return
    for key, item in schema.items():
        if key in SCHEMA_MAP_KEYWORDS and isinstance(item, dict):
            children = [((key, name), child) for name, child in item.items()]
        elif key == "dependencies" and isinstance(item, dict):
            children = [
                ((key, name), child)
                for name, child in item.items()
                if not isinstance(child, list)
            ]
        elif key in SUBSCHEMA_KEYWORDS or key in ("type", "disallow"):
            if isinstance(item, list):
                children = [
                    ((key, index), child)
                    for index, child in enumerate(item)
                    if key in SUBSCHEMA_KEYWORDS or isinstance(child, dict)
                ]
            elif key in SUBSCHEMA_KEYWORDS:
                children = [((key,), item)]
            else:
                continue
        else:
            continue
        for steps, child in children:
            yield from _schema_nodes(child, path + steps)


def unenforced_keywords(schema):
    """The keywords of `schema`, a valid schema, that the output grammar does
    not enforce, each as (keyword, where, why): those of UNENFORCED_KEYWORDS
    that the schema's dialect asserts, a pattern the grammar compiler refuses
    (look-around, word boundaries, backreferences), a bound of
    GRAMMAR_BOUND_KEYWORDS above MAX_GRAMMAR_BOUND, which
    _grammar_compatible_schema leaves out, and oneOf, which the grammar
    enforces as anyOf: one value may match several of its branches."""
    asserted = validators.validator_for(schema).VALIDATORS
    found = []
    for node, path in _schema_nodes(schema):
        if not isinstance(node, dict):
            continue
        where = _pointer(path)
        for keyword, idle in UNENFORCED_KEYWORDS.items():
            if keyword not in node or keyword not in asserted:
                continue
            if keyword == "if" and not {"then", "else"} & node.keys():
                continue
            if idle is not None and any(
                node[keyword] == value and type(node[keyword]) is type(value)
                for value in idle
            ):
                continue
            found.append(
                (
                    keyword,
                    where,
                    f"{keyword} at {where} is not enforced by the output grammar",
                )
            )
        if isinstance(node.get("oneOf"), list) and len(node["oneOf"]) > 1:
            found.append(
                (
                    "oneOf",
                    where,
                    f"oneOf at {where} is enforced only as anyOf by the output grammar",
                )
            )
        pattern = node.get("pattern")
        if isinstance(pattern, str) and not _grammar_takes_pattern(pattern):
            found.append(
                (
                    "pattern",
                    where,
                    f"pattern at {where} uses look-around, a word "
                    "boundary or a backreference, which the output grammar does not "
                    "enforce",
                )
            )
        for keyword in GRAMMAR_BOUND_KEYWORDS:
            bound = node.get(keyword)
            if (
                not isinstance(bound, bool)
                and isinstance(bound, (int, float))
                and bound > MAX_GRAMMAR_BOUND
            ):
                found.append(
                    (
                        keyword,
                        where,
                        f"{keyword} {bound} at {where} is above "
                        f"{MAX_GRAMMAR_BOUND}, the largest the output grammar enforces",
                    )
                )
    return found


def _enforced_schema(schema, found):
    """`schema` without the keywords `found` (unenforced_keywords) names, and
    oneOf read as anyOf: what the grammar holds the answer to, which a
    best-effort response format checks the complete answer against."""
    output = copy.deepcopy(schema)
    places = {where for _, where, _ in found}
    keywords = {keyword for keyword, _, _ in found}
    for node, path in list(_schema_nodes(output)):
        if not isinstance(node, dict) or _pointer(path) not in places:
            continue
        for keyword in keywords & set(node):
            if keyword == "oneOf":
                node["anyOf"] = node.pop("oneOf")
            elif keyword == "if":
                for key in ("if", "then", "else"):
                    node.pop(key, None)
            elif keyword == "contains":
                for key in ("contains", "minContains", "maxContains"):
                    node.pop(key, None)
            elif keyword == "pattern":
                if not _grammar_takes_pattern(node["pattern"]):
                    del node["pattern"]
            elif keyword in GRAMMAR_BOUND_KEYWORDS:
                bound = node[keyword]
                if isinstance(bound, (int, float)) and bound > MAX_GRAMMAR_BOUND:
                    del node[keyword]
            else:
                del node[keyword]
    return output


class BestEffortValidator:
    """A response format's validator that checks an answer only against what
    the grammar enforced (_enforced_schema): an answer that breaks only a
    keyword the grammar did not enforce is returned as the model wrote it.
    `unenforced` names those keywords and where they are, for the request's
    log line and the server's count."""

    def __init__(self, validator, found):
        self._validator = validator
        self.unenforced = tuple((keyword, where) for keyword, where, _ in found)

    def validate(self, value):
        self._validator.validate(value)


# Keywords that apply further schemas to the instance a schema describes.
IN_PLACE_APPLICATORS = {
    "allOf",
    "not",
    "if",
    "then",
    "else",
    "dependentSchemas",
    "dependencies",
    "extends",
    "$dynamicRef",
    "$recursiveRef",
}
SCHEMA_IDENTIFIERS = {
    "$schema",
    "$id",
    "$anchor",
    "$dynamicAnchor",
    "$defs",
    "definitions",
}
# Keywords by which an object says which properties it takes beyond those it
# declares.
MORE_PROPERTIES = {"additionalProperties", "unevaluatedProperties", "patternProperties"}


def _extended(node):
    """Whether other schemas apply to the instance `node` describes, so that
    `node` may declare only some of its properties."""
    keys = set(node) - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS
    if keys & IN_PLACE_APPLICATORS or ("$ref" in keys and keys != {"$ref"}):
        return True
    unions = keys & {"anyOf", "oneOf"}
    return bool(unions and keys - unions - {"type"})


def _applied(root):
    """The schemas of `root` that apply to its instances: those subschemas()
    visits outside its definitions ($defs, definitions), and the definitions
    a local reference among them reaches by its pointer. A definition nothing
    refers to applies to nothing; a reference by anchor is read as reaching
    them all, and definitions below the root as applied."""
    definitions = {
        _pointer((key, name)): definition
        for key in ("$defs", "definitions")
        if isinstance(root, dict) and isinstance(root.get(key), dict)
        for name, definition in root[key].items()
    }
    if definitions:
        root = {
            key: value
            for key, value in root.items()
            if key not in ("$defs", "definitions")
        }
    pending = [root]
    while pending:
        for node in subschemas(pending.pop()):
            if not isinstance(node, dict):
                continue
            yield node
            ref = node.get("$ref")
            if not isinstance(ref, str) or not definitions:
                continue
            ref = "#" + unquote(ref[1:])
            if ref.startswith("#/"):
                # A pointer reaches at most one top-level definition, even
                # when it continues into that definition's children.
                pointer = "/".join(ref.split("/", 3)[:3])
                if pointer in definitions:
                    pending.append(definitions.pop(pointer))
            else:
                pending.extend(definitions.values())
                definitions.clear()


def _strict_schema(schema):
    """The schema a strict tool's arguments are generated to, as XGrammar's
    strict mode generates them: an object that does not
    say which properties it takes beyond those it declares takes none, and
    an array that does not say which items it takes beyond its leading ones
    takes none.

    A schema that other schemas of the same instance extend, as an allOf
    does, may declare only some of its properties, and closing it would
    refuse the others. Leave those schemas as declared. Where composition
    occurs only below the root, the root itself still closes unless it
    could be reused by reference in another context."""
    if any(_extended(node) for node in _applied(schema)):
        if _extended(schema) or any(
            node.keys() & {"$ref", "$dynamicRef", "$recursiveRef"}
            for node in _applied(schema)
        ):
            return schema
        output = schema.copy()
        nodes = (output,)
    else:
        output = copy.deepcopy(schema)
        nodes = subschemas(output)
    for node in nodes:
        if not isinstance(node, dict):
            continue
        keys = set(node)
        # A union or a reference describes its instance by its alternatives
        # or its target, which are closed in their own places.
        if keys & {"anyOf", "oneOf", "$ref"}:
            continue
        kind = node.get("type")
        kinds = kind if isinstance(kind, list) else [kind]
        if "object" in kinds or (kind is None and "properties" in keys):
            if not keys & MORE_PROPERTIES:
                node["additionalProperties"] = False
        if "array" in kinds or (kind is None and "prefixItems" in keys):
            if isinstance(node.get("items"), list):
                if not keys & {"additionalItems", "unevaluatedItems"}:
                    node["additionalItems"] = False
            elif not keys & {"items", "unevaluatedItems"}:
                node["items"] = False
    return output


def _parameter_target(root):
    """Follow only pure root references. A sibling assertion can change
    which arguments the target accepts."""
    node = root
    seen = set()
    while isinstance(node, dict) and (
        node.keys() - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS == {"$ref"}
    ):
        if id(node) in seen:
            return None
        seen.add(id(node))
        node = _referenced(node, root)
    return node


def _strict_tool_schema(schema):
    """Close a strict tool's parameters as an argument object, including
    empty parameters that do not declare an object type."""
    schema = _json_type_names(schema)
    target = _parameter_target(schema)
    if target is True or (
        isinstance(target, dict)
        and not target.keys() - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS
    ):
        return {"type": "object", "additionalProperties": False}
    strict = _strict_schema(schema)
    # Like direct properties, properties behind a pure reference describe
    # an object. Add its type at the call site, leaving other uses alone.
    if (
        target is not schema
        and isinstance(target, dict)
        and "properties" in target
        and "type" not in target
        and not _extended(target)
    ):
        return {**strict, "type": "object"}
    return strict


def _object_root(schema):
    """`schema` with its root an object where it names no type, as framing
    reads a tool's parameters (_argument_shape): a call's arguments are an
    object, and a JSON value of an untyped root is any value. A root `$ref`
    keeps its target's type."""
    if isinstance(schema, dict) and not schema.keys() & {"type", "$ref"}:
        return {**schema, "type": "object"}
    return schema


def _lookup_tool_reference(ref, root):
    if not isinstance(ref, str) or not ref.startswith("#"):
        raise APIError(400, "unsupported tool parameter reference")
    fragment = unquote(ref[1:])
    if not fragment:
        return root
    if fragment.startswith("/"):
        current = root
        for part in fragment[1:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(current, list) and re.fullmatch(r"0|[1-9][0-9]*", part):
                index = int(part)
                if index < len(current):
                    current = current[index]
                    continue
            elif isinstance(current, dict) and part in current:
                current = current[part]
                continue
            raise APIError(400, f"unresolved tool parameter reference: {ref}")
        return current
    for node in subschemas(root):
        if isinstance(node, dict) and fragment in (
            node.get("$anchor"),
            node.get("$dynamicAnchor"),
        ):
            return node
    raise APIError(400, f"unresolved tool parameter reference: {ref}")


def _referenced(node, root):
    """The schema a local reference of `node` names, or None."""
    try:
        return _lookup_tool_reference(node.get("$ref"), root)
    except APIError:
        return None


def _enumeration(node):
    """The values a schema node lists, as an enum or a const; None if it
    lists none, as an enum that is not a list does."""
    if "const" in node:
        return [node["const"]]
    values = node.get("enum")
    return values if isinstance(values, list) else None


# The JSON type of each kind of value json_codec reads.
JSON_TYPES = {
    type(None): "null",
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
    list: "array",
    dict: "object",
}
# The JSON type a schema's type name stands for, whatever its case and the
# space around it: a JSON type by its own name or by a common alias. Any other
# name stands for no JSON type. A tool's schema is read with each name that
# stands for one spelled as that type's name (_json_type_names).
TYPE_NAMES = {name: name for name in JSON_TYPES.values()} | {
    "str": "string",
    "text": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "dict": "object",
    "list": "array",
}


def _spelled_types(kind):
    """A schema's type with each name that stands for a JSON type
    (TYPE_NAMES) spelled as that type's name, and anything else as
    written."""
    if isinstance(kind, list):
        return [
            _spelled_types(item) if isinstance(item, str) else item for item in kind
        ]
    return TYPE_NAMES.get(kind.strip().lower(), kind) if isinstance(kind, str) else kind


def _json_type_names(schema):
    """`schema` with its types spelled as the JSON types they stand for
    (_spelled_types), as framing, the types it gives a tool's values and a
    strict tool's grammar read it: a copy where any is spelled otherwise,
    else `schema` itself. Data a reference reaches, which is not a schema,
    keeps its type names as written."""
    if all(
        _spelled_types(node["type"]) == node["type"]
        for node in subschemas(schema)
        if isinstance(node, dict) and "type" in node
    ):
        return schema
    output = copy.deepcopy(schema)
    for node in subschemas(output):
        if isinstance(node, dict) and "type" in node:
            node["type"] = _spelled_types(node["type"])
    return output


def _json_type(name):
    """The JSON type a type name names in a schema whose types are spelled
    as JSON types (_json_type_names); None where it names none, as anything
    but a name does."""
    return name if name in JSON_TYPES.values() else None


def _narrowed(types, other):
    """The types of a value both `types` and `other` admit; None admits any."""
    if types is None or other is None:
        return other if types is None else types
    both = types & other
    if (
        "number" in types
        and "integer" in other
        or "integer" in types
        and "number" in other
    ):
        both |= {"integer"}
    return frozenset(both)


def schema_types(schema, root):
    """The JSON types a value of `schema` may take, by which a parameter's
    text converts; None where it constrains no type. Those its type names
    name (_json_type), unless one of them names none: such a type
    constrains none, as framing reads it. Else those of its enum or const
    values, else those its anyOf or oneOf members take together, narrowed by
    its allOf members and the target of its local reference. A member that
    constrains no type, such as one met again inside its own reading,
    neither widens nor narrows the others'."""
    return _type_reader(root)(schema)


def _type_reader(root):
    """What reads schema_types of schemas within `root`, each node once
    whatever schema it is read for: the parameters of a tool read the
    definitions they share once."""
    types = {}

    def read(node):
        # Each node is read once.
        if not isinstance(node, dict):
            return frozenset() if node is False else None
        if id(node) not in types:
            types[id(node)] = None
            types[id(node)] = own(node)
        return types[id(node)]

    def own(node):
        kind = node.get("type")
        values = _enumeration(node)
        members = node.get("anyOf", node.get("oneOf"))
        if isinstance(kind, (str, list)):
            kinds = [kind] if isinstance(kind, str) else kind
            named = frozenset(_json_type(item) for item in kinds)
            result = None if None in named else named
        elif values is not None:
            result = frozenset(
                JSON_TYPES[type(value)] for value in values if type(value) in JSON_TYPES
            )
        elif isinstance(members, list) and members:
            union = [types for member in members if (types := read(member)) is not None]
            result = frozenset().union(*union) if union else None
        else:
            result = None
        narrowing = node.get("allOf")
        narrowing = list(narrowing) if isinstance(narrowing, list) else []
        if "$ref" in node and (target := _referenced(node, root)) is not None:
            narrowing.append(target)
        for member in narrowing:
            result = _narrowed(result, read(member))
        return result

    return read


def _literal_texts(schema, root):
    """The values a parameter of `schema` takes when the schema lists them
    all, as the grammar writes each in a call's value tags: a string as its
    text, any other value as JSON. An enum or const lists its values, a
    schema whose only type is null or boolean lists that type's, a union
    lists its members' and a local reference its target's, narrowed by allOf
    members that list theirs. None when the schema does not list them."""
    texts = {}

    def read(node):
        # Each node is read once, and a node met again inside its own reading
        # lists nothing.
        if id(node) in texts:
            return texts[id(node)]
        texts[id(node)] = None
        if not isinstance(node, dict):
            return None
        values = _enumeration(node)
        kind = node.get("type")
        kind = kind[0] if isinstance(kind, list) and len(kind) == 1 else kind
        members = node.get("anyOf", node.get("oneOf"))
        if values is not None:
            result = dict.fromkeys(
                value
                if isinstance(value, str)
                else json.dumps(value, separators=(",", ":"))
                for value in values
            )
        elif kind in ("null", "boolean"):
            result = dict.fromkeys(["null"] if kind == "null" else ["true", "false"])
        elif isinstance(members, list) and members:
            result = {}
            for member in members:
                if (member_texts := read(member)) is None:
                    result = None
                    break
                result.update(member_texts)
        elif "$ref" in node and (target := _referenced(node, root)) is not None:
            result = read(target)
        else:
            result = None
        narrowing = node.get("allOf")
        for member in narrowing if isinstance(narrowing, list) else ():
            if (member_texts := read(member)) is not None:
                result = (
                    member_texts
                    if result is None
                    else {text: None for text in result if text in member_texts}
                )
        texts[id(node)] = result
        return result

    result = read(schema)
    return None if result is None else list(result)


def _definitions(schema):
    """The $defs of `schema`; none where it holds no object there."""
    definitions = schema.get("$defs") if isinstance(schema, dict) else None
    return definitions if isinstance(definitions, dict) else {}


def _schema_with_root(schema, root):
    def local_refs(value):
        for node in subschemas(value):
            ref = node.get("$ref") if isinstance(node, dict) else None
            if isinstance(ref, str) and ref.startswith("#"):
                yield node

    if next(local_refs(schema), None) is None:
        return schema
    root_defs, schema_defs = _definitions(root), _definitions(schema)
    name = "__splash_root"
    while name in root_defs or name in schema_defs:
        name += "_"
    prefix = f"#/$defs/{name}"

    def rebase(value):
        output = copy.deepcopy(value)
        for node in local_refs(output):
            if node["$ref"] == "#" or node["$ref"].startswith("#/"):
                node["$ref"] = prefix + node["$ref"][1:]
        return output

    output = rebase(schema)
    output["$defs"] = {**_definitions(output), name: rebase(root)}
    return output


def _schema_combination(keyword, values):
    identity = keyword == "allOf"
    # A definition reached through several references combines once.
    values = list(
        {id(value): value for value in values if value is not identity}.values()
    )
    if not values:
        return identity
    if any(value is not identity and isinstance(value, bool) for value in values):
        return not identity
    if len(values) == 1:
        return values[0]
    return {keyword: values}


def _json_size(value, limit):
    """Approximate serialized size of ``value``, counted no further than ``limit``."""
    size, pending = 0, [value]
    while pending and size <= limit:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        size += len(value) if isinstance(value, str) else 1
    return size


def _keyword(node, key, kind, default):
    """The value of keyword `key` of `node`, which framing reads as a
    `kind`; `default`, as if it were absent, where it holds another kind."""
    value = node.get(key, default)
    return value if isinstance(value, kind) else default


def _charge(budget, size):
    """Take `size` from what a framing budget has left, refusing what it
    cannot hold."""
    budget[0] -= size
    if budget[0] < 0:
        raise APIError(400, "tool parameter schemas are too complex")


def _argument_shape(root, budget):
    """Project a tool's object fields for XML framing: the properties, the
    required names and the additionalProperties of its arguments, each value
    a node of `root` or a combination of its nodes.

    The projection keeps every value a field may take rather than choosing a
    branch before the model has written the discriminator or dependent
    properties, so assertions across fields go unenforced.

    A keyword can hold anything (an older dialect leaves newer keywords
    unchecked, a reference can reach data that is not a schema, and a
    non-strict tool's schema is not checked), so a keyword holding another
    kind of value than it takes constrains nothing, as one its dialect does
    not define, and nor do a non-schema where a schema belongs, a type name
    that stands for no JSON type (TYPE_NAMES, such as Draft 3's "any") or a
    dangling reference.
    """

    def combine(shapes, union=False):
        if union:
            shapes = [shape for shape in shapes if shape is not None]
            if not shapes:
                return None
        elif any(shape is None for shape in shapes):
            return None
        if not shapes:
            return {"properties": {}, "required": [], "additionalProperties": True}
        names = dict.fromkeys(name for shape in shapes for name in shape["properties"])
        _charge(budget, len(names) * len(shapes))
        required = set(shapes[0]["required"])
        for shape in shapes[1:]:
            if union:
                required.intersection_update(shape["required"])
            else:
                required.update(shape["required"])
        keyword = "anyOf" if union else "allOf"
        return {
            "properties": {
                name: _schema_combination(
                    keyword,
                    [
                        shape["properties"].get(name, shape["additionalProperties"])
                        for shape in shapes
                    ],
                )
                for name in names
            },
            "required": sorted(required),
            "additionalProperties": _schema_combination(
                keyword, [shape["additionalProperties"] for shape in shapes]
            ),
        }

    references = {}

    def project(node, visiting):
        if node is False:
            return None
        if not isinstance(node, dict):
            # True constrains nothing, as does a value that is not a schema.
            node = {}
        kind = _keyword(node, "type", (str, list), "object")
        names = [kind] if isinstance(kind, str) else kind
        # A type allows no object only where it names JSON types alone, none
        # of them object.
        if all(_json_type(name) not in (None, "object") for name in names):
            return None
        properties = dict(_keyword(node, "properties", dict, {}))
        additional = node.get("additionalProperties", True)
        patterns = list(_keyword(node, "patternProperties", dict, {}).values())
        if patterns:
            additional = _schema_combination("anyOf", [additional, *patterns])
        required = [
            name
            for name in _keyword(node, "required", list, [])
            if isinstance(name, str)
        ]
        for name in required:
            properties.setdefault(name, additional)
        shape = {
            "properties": properties,
            "required": required,
            "additionalProperties": additional,
        }
        shapes = [shape]
        ref = _keyword(node, "$ref", str, None)
        if ref is not None:
            if ref in visiting:
                raise APIError(400, "cyclic direct tool argument reference")
            if ref not in references:
                references[ref] = project(_referenced(node, root), visiting | {ref})
            shapes.append(references[ref])
        for child in _keyword(node, "allOf", list, []):
            shapes.append(project(child, visiting))
        for keyword in ("anyOf", "oneOf"):
            children = _keyword(node, keyword, list, None)
            if children is not None:
                shapes.append(
                    combine([project(child, visiting) for child in children], True)
                )
        if "if" in node:
            shapes.append(
                combine(
                    [
                        project(node.get("then", {}), visiting),
                        project(node.get("else", {}), visiting),
                    ],
                    True,
                )
            )
        for child in _keyword(node, "dependentSchemas", dict, {}).values():
            shapes.append(
                combine([project(child, visiting), project({}, visiting)], True)
            )
        choices = _enumeration(node)
        if choices is not None:
            objects = [value for value in choices if isinstance(value, dict)]
            if not objects:
                return None
            shapes.append(
                combine(
                    [
                        {
                            "properties": {
                                name: {"const": value} for name, value in obj.items()
                            },
                            "required": list(obj),
                            "additionalProperties": False,
                        }
                        for obj in objects
                    ],
                    True,
                )
            )
        return combine(shapes)

    shape = project(root, set())
    if shape is None:
        raise APIError(400, "tool parameters must allow a top-level JSON object")
    return shape


def tool_argument_schema(root, budget):
    """A strict tool's arguments as its grammar generates them: their
    projection (_argument_shape), each value made a schema of its own, with
    a copy of the root schema where it refers to the root."""

    def framed(value):
        # Shared definitions repeat in the serialized grammar; count them all.
        _charge(budget, _json_size(value, budget[0]))
        framed_value = _schema_with_root(value, root)
        if framed_value is not value:
            _charge(budget, _json_size(root, budget[0]))
        return framed_value

    shape = _argument_shape(root, budget)
    shape["type"] = "object"
    shape["properties"] = {
        name: framed(value) for name, value in shape["properties"].items()
    }
    shape["additionalProperties"] = framed(shape["additionalProperties"])
    return shape


def _lark_regex(pattern):
    return "/" + pattern.replace("/", r"\/") + "/"


def _text_rule(*tags):
    """The TEXT lexeme: any text that spells none of `tags`."""
    spelled = "|".join(re.escape(tag) for tag in tags)
    return "TEXT: /(?s:.*)/ & ~" + _lark_regex(f"(?s:.*)({spelled})(?s:.*)")


# What the grammars write reads back as written: a name neither starts nor
# ends with the space reading strips and is no longer than reading takes, and
# raw text does not run past its value's close.
_RAW_VALUE = "/(?s:.*)/"


def _name(syntax):
    """The lexeme of a name the model chooses in a call of `syntax`: one
    that reads back as written. Where the call's tags hold names as
    attribute values (ToolCallSyntax.attribute_names), it holds no quote
    either: the quote ends the attribute, and lexing cannot back off."""
    quote = '"' if syntax.attribute_names else ""
    edge, inside = rf"[^<>{quote} \t\n\r]", rf"[^<>{quote}\n\r]"
    return _lark_regex(rf"{edge}({inside}{{0,{MAX_NAME_LENGTH - 2}}}{edge})?")


def _tags(syntax, *tags):
    """Tags of `syntax` in a row, as a grammar writes them: each as its token
    where the tags are tokens of the family's tokenizer (Flint's), which the
    grammar compiler takes apart from text, so text cannot spell them; else
    their text as one string."""
    if syntax.tags_are_tokens:
        return " ".join(tag for tag in tags if tag)
    return json.dumps("".join(tags))


def _written(chat_format, parts):
    """`parts` of the template's text (ChatFormat.tag_parts) as a grammar
    writes them: each visible tag, a special token, as that token, and the
    text between them as a string."""
    return " ".join(
        part if part in chat_format.visible_tags else json.dumps(part) for part in parts
    )


def _function_opening(chat_format, name):
    """What follows the call's tag in a grammar's call of tool `name`, up to
    its arguments: the tags around the name, and the name as text. Where the
    call's tags are text, a visible tag among them is still its token."""
    syntax = chat_format.call_syntax
    if syntax.tags_are_tokens:
        return " ".join(
            part
            for part in (syntax.name_open, json.dumps(name), syntax.name_close)
            if part
        )
    return _written(chat_format, chat_format.tag_parts(syntax.function_opening(name)))


def _key_tags(syntax):
    """The tags around a parameter's name in a grammar, up to its value. The
    name is a lexeme of its own: one spanning "<parameter=url>" would win
    over another name that starts like it, and lexing cannot back off."""
    return _tags(syntax, syntax.key_open), _tags(
        syntax, syntax.key_close, syntax.value_open
    )


def _raw_value(syntax, rule):
    """The rules of a raw value, rule `rule`, with its close: where the tags
    are text, any text up to the close's first spelling, its suffix; where
    they are tokens, any text but a spelling of the close, then its token
    (_value_terminals)."""
    if syntax.tags_are_tokens:
        return [f"{rule}: RAW_VALUE {syntax.value_close}"]
    return [f"{rule}[suffix={json.dumps(syntax.value_close)}]: {_RAW_VALUE}"]


def _value_terminals(syntax):
    """The terminal the raw values of `syntax` read where its tags are
    tokens."""
    if not syntax.tags_are_tokens:
        return []
    spelled = _lark_regex(f"(?s:.*){re.escape(syntax.value_close)}(?s:.*)")
    return [f"RAW_VALUE: {_RAW_VALUE} & ~{spelled}"]


def _json_arguments(schema):
    """The arguments of a call of the "json" kind (ToolCallSyntax.arguments):
    one JSON value of `schema`."""
    return (
        "%llguidance {}\nstart: %json "
        + json.dumps(_grammar_compatible_schema(schema), separators=(",", ":"))
        + "\n"
    )


def _gemma_arguments(syntax):
    """The arguments of a call of the "gemma" kind (ToolCallSyntax), after
    its header's "{" through the object's "}": key:value pairs in Gemma 4's
    notation as its template writes them, keys bare, a string between two
    of the syntax's string_quote tokens, a JSON number, true, false or null,
    an object or a list of such values. Any such object: the notation does
    not yet carry a tool's schema."""
    pairs = '(gemma_pair ("," gemma_pair)*)?'
    return (
        "\n".join(
            [
                "%llguidance {}",
                f'start: {pairs} "}}"',
                'gemma_pair: GEMMA_KEY ":" gemma_value',
                "gemma_value: gemma_string | gemma_object | gemma_array "
                '| GEMMA_NUMBER | "true" | "false" | "null"',
                f'gemma_object: "{{" {pairs} "}}"',
                'gemma_array: "[" (gemma_value ("," gemma_value)*)? "]"',
                f"gemma_string: {syntax.string_quote} GEMMA_TEXT {syntax.string_quote}",
                "GEMMA_KEY: " + _lark_regex(r"[^\s:{}\[\],<]+"),
                "GEMMA_NUMBER: "
                + _lark_regex(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?"),
                f"GEMMA_TEXT: {_RAW_VALUE}",
            ]
        )
        + "\n"
    )


def _free_arguments(syntax):
    """The arguments of a tool that is not strict: parameters in the chat
    template's tags, each with any name and raw text, or for a call of the
    "json" kind any object, or of the "gemma" kind any object in its
    notation."""
    if syntax.arguments == "json":
        return _json_arguments({"type": "object"})
    if syntax.arguments == "gemma":
        return _gemma_arguments(syntax)
    key_open, key_close = _key_tags(syntax)
    rules = [
        "%llguidance {}",
        "start: parameter*",
        f"parameter: {key_open} NAME {key_close} value",
        *_raw_value(syntax, "value"),
        f"NAME: {_name(syntax)}",
        *_value_terminals(syntax),
    ]
    return "\n".join(rules) + "\n"


def _union_members(schema):
    """The members of a schema that is only a union of them; otherwise the
    schema itself."""
    if isinstance(schema, dict):
        members = schema.get("anyOf", schema.get("oneOf"))
        others = set(schema) - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS
        if isinstance(members, list) and members and others <= {"anyOf", "oneOf"}:
            return members
    return [schema]


def _parameter_rules(rule, prefix, value_schema, syntax):
    """The rules of a parameter of a strict tool, its value written as the
    template writes values, a string as its text and any other value as
    JSON, then the syntax's value close: raw text when it may be any string,
    else one of the values each member of its union lists, or JSON of the
    members that list none. None when no value is possible. Framing makes
    each parameter schema self-contained, so it is its own reference root:
    the members that list no value are one JSON schema, the parameter schema
    with them as its union, whose references reach its definitions as they
    are, and the grammar grows with the parameter schema alone."""
    closing = _tags(syntax, syntax.value_close)
    if value_schema is False:
        return None
    rules, choices, structured = [], [], []
    for member in _union_members(value_schema):
        texts = _literal_texts(member, value_schema)
        if texts is None:
            types = schema_types(member, value_schema)
            if types is None or "string" in types:
                # Any text may be the value; the listed ones are among it.
                return [
                    f"{rule}: {prefix} {rule}_value",
                    *_raw_value(syntax, f"{rule}_value"),
                ]
            structured.append(member)
            continue
        for text in texts:
            if syntax.value_close in text:
                raise APIError(400, "tool parameter enum contains XML framing")
            if text:
                choices.append(json.dumps(text))
            else:
                rules.append(f"{rule}_empty_{len(rules)}:")
                choices.append(f"{rule}_empty_{len(rules) - 1}")
    if structured:
        schema = (
            value_schema
            if structured[0] is value_schema
            else {
                **{
                    key: value
                    for key, value in value_schema.items()
                    if key not in ("anyOf", "oneOf")
                },
                "anyOf": structured,
            }
        )
        schema = _grammar_compatible_schema(schema)
        choices.append(f"%json {json.dumps(schema, separators=(',', ':'))}")
    if not choices:
        return None
    return [
        *rules,
        f"{rule}: {prefix} ({' | '.join(dict.fromkeys(choices))}) {closing}",
    ]


def _argument_grammar(schema, syntax):
    """The arguments of a strict tool: the declared parameters in schema
    order, each required one present, then any others the schema allows. A
    declared name is written as the call's tags hold it
    (ToolCallSyntax.escaped_name)."""
    key_open, key_close = _key_tags(syntax)
    properties = schema["properties"]
    required = schema["required"]
    written = [json.dumps(syntax.escaped_name(name)) for name in properties]
    rules = []
    sequence = []
    for index, (name, value_schema) in enumerate(properties.items()):
        rule = f"parameter_{index}"
        prefix = f"{key_open} {written[index]} {key_close}"
        if value_schema is not False and not is_tag_name(name):
            raise APIError(400, "invalid tool parameter name")
        parameter_rules = _parameter_rules(rule, prefix, value_schema, syntax)
        if parameter_rules is None:
            if name in required:
                raise APIError(
                    400, f"required tool parameter cannot have a value: {name}"
                )
            continue
        rules.extend(parameter_rules)
        sequence.append(rule + ("" if name in required else "?"))
    extra_rules = _parameter_rules(
        "extra",
        f"{key_open} EXTRA_NAME {key_close}",
        schema["additionalProperties"],
        syntax,
    )
    if extra_rules is not None:
        # Other names are those the tool does not declare.
        declared = " | ".join(written)
        rules.append(
            f"EXTRA_NAME: {_name(syntax)}" + (f" & ~({declared})" if declared else "")
        )
        rules.extend(extra_rules)
        sequence.append("extra*")
    rules.extend(_value_terminals(syntax))
    return (
        "%llguidance {}\nstart:"
        + "".join(f" {item}" for item in sequence)
        + "\n"
        + "\n".join(rules)
        + "\n"
    )


def _reasoning(thinking, chat_format, reasoning=True):
    """The reasoning a grammar lets come before its answer, as the first item
    of its start and the rule that item names: where the generation prompt
    opened a think block (thinking), its text up to the block's close; where
    the model opens one itself with its tokens (think_start_ids), an
    optional block from them to its close, unless the request's model
    writes no reasoning (reasoning false; Frontend._reasoning_off);
    otherwise none. A model that opens its
    reasoning otherwise writes its turn as messages, whose grammar holds its
    reasoning's (_turn; ChatFormat's check). Each tag is its token, as the
    template writes it, and the text between is TEXT, which cannot spell the
    close. The whitespace that sets a constrained answer apart from the
    reasoning, as the template's blank line after the close does, is the
    rule's too: an answer no reasoning comes before starts at its first
    token."""
    close = f"<[{chat_format.think_end_id}]>"
    if thinking:
        return "think ", f"think: TEXT {close} WS"
    if not (chat_format.think_start_ids and reasoning):
        return "", None
    opening = " ".join(f"<[{token}]>" for token in chat_format.think_start_ids)
    return "think? ", f"think: {opening} TEXT {close} WS"


def _written_tags(chat_format, text):
    """`text`, a frame or close of the chat format, as a grammar writes it:
    its visible tags (special tokens, ChatFormat.frame_tags), each as its
    token, and the text a frame holds between them as text."""
    return _written(chat_format, chat_format.frame_tags(text))


def _json(schema):
    """A JSON value of `schema` as a grammar item."""
    return "%json " + json.dumps(
        _grammar_compatible_schema(schema), separators=(",", ":")
    )


def _answer(schema, chat_format):
    """A JSON answer of `schema`, in the frame of the answer's text where the
    chat format frames it (text_frames, text_close)."""
    answer = _json(schema)
    if chat_format.text_frames:
        opening = _written_tags(chat_format, chat_format.text_frames[0])
        close = _written_tags(chat_format, chat_format.text_close)
        answer = f"{opening} {answer} {close}"
    return answer


def _answer_text(chat_format):
    """The answer's text as a grammar item, and its rule: TEXT, where the
    answer is the text outside other blocks; blocks of it in their frame
    where the chat format frames it."""
    if not chat_format.text_frames:
        return "TEXT", None
    opening = _written_tags(chat_format, chat_format.text_frames[0])
    close = _written_tags(chat_format, chat_format.text_close)
    return "texts", f"texts: ({opening} TEXT {close})*"


def _turn(chat_format, thinking, call, *, parallel, required, schema, reasoning=True):
    """The turn of a format whose messages close only where another follows
    (ChatFormat.stop_closes), as a grammar's start and the rules it names
    but the calls': its messages with their close between them, and the
    last with its close or without, since the turn's stop token closes it.
    A message that another follows (pre) is the reasoning, where it returns
    after text (reasoning_returns) and the request's model writes it
    (reasoning true; Frontend._reasoning_off), or text in the frame of a
    turn that goes
    on (interim_frame, else the answer's): any number of them come before a
    call and between calls. Where no call may start it is the reasoning
    alone: such text stands beside a turn's calls, and a model that would
    call and may not wrote one such message after another to the output's
    limit, never coming to its answer. Beside a `schema` it is the
    reasoning alone too:
    the answer's text is then its JSON alone, and reading takes the first
    text of such a turn for the answer's (StreamingToolCallProjector), so
    text before a call would hide the call in it. The answer, its text or
    the JSON of `schema`, is the turn's last message. `call` is the calls'
    item, None where no call may start. A required choice holds a call, one
    without parallel calls ends with its call, and beside a schema an auto
    choice is its calls or the JSON answer."""
    lead, lead_rule = "", None
    if thinking or not chat_format.reasoning_returns:
        # The reasoning the prompt opened, or one block before the turn.
        lead, lead_rule = _reasoning(thinking, chat_format, reasoning)
    # The rules the start names, each once, in the order it comes to them.
    rules = []

    def message(name, frame, text="TEXT"):
        """The rule of a message in `frame`, without its close, by name."""
        rule = f"{name}: {_written_tags(chat_format, frame)} {text}"
        if rule not in rules:
            rules.append(rule)
        return name

    answer_frame = chat_format.text_frames[0]
    text_close = _written_tags(chat_format, chat_format.text_close)
    call_close = chat_format.call_syntax.call_close
    # The messages that another follows, each with its close.
    closed = []
    if chat_format.reasoning_returns and reasoning:
        reason = message("reason", chat_format.think_open)
        closed.append(f"{reason} <[{chat_format.think_end_id}]>")
    if schema is None and call is not None:
        aside = (
            message("aside", chat_format.interim_frame)
            if chat_format.interim_frame
            else message("final", answer_frame)
        )
        closed.append(f"{aside} {text_close}")
    if closed:
        rules.append("pre: " + " | ".join(closed))
    before = "pre* " if closed else ""

    def last():
        """The answer, the turn's last message, with its close or without."""
        if schema is None:
            return f"{message('final', answer_frame)} ({text_close})?"
        return f"{message('answer', answer_frame, _json(schema))} ({text_close})?"

    # Past a call the turn goes on with its close: more messages that each
    # close, and a last one that need not.
    more = f"(pre | {call} {call_close})*" if closed else f"({call} {call_close})*"
    if call is None:
        body = f"({last()})?" if schema is None else last()
    elif required or schema is not None:
        # A call comes, after the messages that may come before one.
        body = f"{call} ({call_close})?"
        if parallel:
            ends = f"({call})?" if schema is not None else f"({call} | {last()})?"
            body = f"{call} ({call_close} {more} {ends})?"
        if not required:
            body = f"(({body}) | ({last()}))"
    elif parallel:
        before, body = "", f"{more} ({call} | {last()})?"
    else:
        body = f"({call} ({call_close})? | {last()})?"
    if lead_rule is not None:
        rules.append(lead_rule)
    return f"{lead}{before}{body}", rules


def _turn_text_rule(chat_format):
    """The TEXT of a turn written as messages (_turn): text that spells
    neither the tag that opens a message nor a message's close."""
    tags = (
        chat_format.call_syntax.call_tag,
        chat_format.think_close,
        chat_format.text_close,
    )
    return _text_rule(*dict.fromkeys(tags))


def json_grammar(schema, thinking, *, chat_format, reasoning=True):
    """The output grammar of a request with a response schema and no tools:
    the reasoning chat_format lets come first (_reasoning), then the JSON,
    in the answer's frame where the format has one; a turn of messages where
    the format writes one (_turn)."""
    if chat_format.stop_closes:
        body, rules = _turn(
            chat_format,
            thinking,
            None,
            parallel=False,
            required=False,
            schema=schema,
            reasoning=reasoning,
        )
        grammar = ["%llguidance {}", f"start: {body}", *rules]
        grammar += [WHITESPACE_RULE, _turn_text_rule(chat_format)]
        return "\n".join(grammar) + "\n"
    think, think_rule = _reasoning(thinking, chat_format, reasoning)
    grammar = [
        "%llguidance {}",
        f"start: {think}{_answer(schema, chat_format)}",
    ]
    if think_rule is not None:
        grammar.append(think_rule)
        grammar.append(_text_rule(chat_format.think_close))
    grammar.append(WHITESPACE_RULE)
    return "\n".join(grammar) + "\n"


def normalize_response_format(value):
    """A request's response schema and the validator of its complete answer.
    A schema whose json_schema.strict is true (OpenAI's default is false in
    Chat and Responses; Messages, whose structured outputs are always strict,
    sets it) is refused with a keyword the grammar does not enforce. Any
    other is best effort, as OpenAI's strict false: the grammar enforces what
    it can, and the answer is checked against that alone
    (BestEffortValidator)."""
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise APIError(400, "response_format must be an object")
    kind = value.get("type")
    if kind == "text":
        return None, None
    if kind == "json_object":
        schema = {"type": "object"}
    elif kind == "json_schema":
        wrapper = value.get("json_schema")
        schema = wrapper.get("schema") if isinstance(wrapper, dict) else None
        if not isinstance(schema, (dict, bool)):
            raise APIError(400, "response_format.json_schema.schema is required")
    else:
        raise APIError(400, "unsupported response_format")
    _check_depth(schema, "invalid response schema")
    if ref := _remote_ref(schema):
        raise APIError(400, f"remote schema reference is not allowed: {ref}")
    try:
        validator = build_validator(schema)
    except SchemaError as error:
        raise APIError(400, f"invalid response schema: {error.message}") from error
    strict = kind == "json_schema" and value["json_schema"].get("strict")
    if strict is not None and not isinstance(strict, bool):
        raise APIError(400, "response_format.json_schema.strict must be a boolean")
    if found := unenforced_keywords(schema):
        if strict:
            raise APIError(400, f"unsupported output schema: {found[0][2]}")
        try:
            enforced = build_validator(_enforced_schema(schema, found))
        except SchemaError as error:
            raise APIError(400, f"invalid response schema: {error.message}") from error
        validator = BestEffortValidator(enforced, found)
    return schema, validator


def _check_tool_schema(name, schema):
    """Refuse strict tool `name`'s schema, from which its grammar is built, if
    it nests too deep, refers to another document or breaks its dialect's
    meta-schema. A keyword its grammar does not enforce is left out of the
    grammar (_grammar_compatible_schema), as a call is not validated after
    it: clients send strict tools with look-around patterns on every turn."""
    _check_depth(schema, f"invalid tool schema for {name}")
    if ref := _remote_ref(schema):
        raise APIError(400, f"remote tool schema reference is not allowed: {ref}")
    try:
        check_schema(schema)
    except SchemaError as error:
        raise APIError(
            400, f"invalid tool schema for {name}: {error.message}"
        ) from error


def redeclared(declarations):
    """What `declarations`, each a mapping of the names one list declares to
    their definitions, declare together, in order: each name once, in the
    place of its first declaration, as its last defines it. A later list's
    tool replaces the one of its name before it, as a client whose tool
    changed during a conversation declares it again, so that a call follows
    a name's last definition."""
    merged = {}
    for declared in declarations:
        merged |= declared
    return merged


def declared_tools(lists):
    """The tools that `lists`, lists of tools normalize_tools normalized,
    declare together (redeclared), as one list declares them; None for
    none."""
    tools = redeclared(
        {tool["function"]["name"]: tool for tool in listed} for listed in lists
    )
    return list(tools.values()) or None


def normalize_tools(
    tools, tool_choice, parallel, responses_tools=None, declarations=()
):
    """The tools of a request, its top-level `tools` then those of each list
    its system messages declare, `declarations`, each list normalized, in
    order, and its ToolPolicy, None where it offers none. A list names a
    tool once, and the lists declare their tools together (redeclared)."""
    if parallel is None:
        parallel = True
    if not isinstance(parallel, bool):
        raise APIError(400, "parallel_tool_calls must be a boolean")
    if tools is not None and not isinstance(tools, list):
        raise APIError(400, "tools must be an array")
    if tools is None and not declarations:
        if tool_choice not in (None, "none", "auto"):
            raise APIError(400, "tool_choice requires tools")
        return [[]], None
    lists, definitions = [], []
    for listed in (tools or [], *declarations):
        normalized, defined = [], {}
        for tool in listed:
            # A tool that names no type is a function, the only kind there
            # is, and the template declares it as one.
            if not isinstance(tool, dict) or tool.get("type") not in (
                None,
                "function",
            ):
                raise APIError(400, "only function tools are supported")
            if tool.get("type") is None:
                tool = {"type": "function"} | {
                    key: value for key, value in tool.items() if key != "type"
                }
            normalized.append(tool)
            function = tool.get("function")
            if not isinstance(function, dict):
                raise APIError(400, "a function tool needs a function object")
            name = function.get("name")
            if not is_tag_name(name):
                raise APIError(400, f"tool name must be {TAG_NAME_RULE}")
            if name in defined:
                raise APIError(400, f"duplicate tool name: {name}")
            schema = function.get("parameters")
            if schema is None:
                schema = {}
            if not isinstance(schema, (dict, bool)):
                raise APIError(400, f"invalid tool schema for {name}")
            strict = function.get("strict")
            if strict is not None and not isinstance(strict, bool):
                raise APIError(400, f"strict must be a boolean for tool {name}")
            if strict:
                _check_tool_schema(name, schema)
            else:
                # Only a strict tool's grammar is built from its schema. Any
                # other's gives the types its values convert by wherever it
                # can be read, valid or not; one nested too deep to read
                # only describes the tool, and its values convert as those
                # of a parameter it does not declare.
                try:
                    _check_depth(schema, f"invalid tool schema for {name}")
                except APIError:
                    schema = None
            defined[name] = (schema, bool(strict))
        lists.append(normalized)
        definitions.append(defined)
    latest = redeclared(definitions)
    schemas = {name: schema for name, (schema, _) in latest.items()}
    marked = {name for name, (_, strict) in latest.items() if strict}
    choice = "auto" if tool_choice is None else tool_choice
    if not schemas:
        if choice not in ("auto", "none"):
            raise APIError(400, "tool_choice requires at least one tool")
        return lists, None
    if choice == "none":
        # The prompt keeps every tool; the grammar lets no call start.
        return lists, ToolPolicy(
            schemas={},
            required=False,
            parallel=parallel,
            strict=frozenset(),
            constrained=True,
            responses_tools=responses_tools or {},
            declared=frozenset(schemas),
        )
    declared = frozenset(schemas)
    if isinstance(choice, dict):
        function = choice.get("function", {})
        name = function.get("name") if isinstance(function, dict) else None
        if (
            choice.get("type") not in (None, "function")
            or not isinstance(name, str)
            or name not in schemas
        ):
            raise APIError(400, "invalid named tool_choice")
        # The prompt keeps every tool; the grammar forces the call, exactly
        # one, as a forced function is defined.
        schemas = {name: schemas[name]}
        parallel = False
    elif choice not in ("auto", "required"):
        raise APIError(400, "invalid tool_choice")
    strict = frozenset(marked & schemas.keys())
    # A strict tool's schema compiles into its grammar, so its references
    # must resolve.
    for name in strict:
        for node in subschemas(schemas[name]):
            if isinstance(node, dict) and "$ref" in node:
                _lookup_tool_reference(node["$ref"], schemas[name])
    # A grammar holds the calls to the template's tags when the choice
    # requires one, when it may make at most one, and beside a strict tool,
    # whose arguments it generates; otherwise the model writes them freely.
    policy = ToolPolicy(
        schemas=schemas,
        required=choice != "auto",
        parallel=parallel,
        strict=strict,
        constrained=choice != "auto" or not parallel or bool(strict),
        responses_tools=responses_tools or {},
        declared=declared,
    )
    return lists, policy


def tool_grammar(
    policy, thinking, response_schema=None, *, chat_format, reasoning=True
):
    """The output grammar of a request whose tool calls are constrained, or
    whose tools stand beside a response schema: after the reasoning
    chat_format lets come first (_reasoning), each call names an offered tool
    in the chat template's layout (chat_format.call_syntax), with a strict
    tool's arguments generated to its schema and any other's free. A
    required choice starts with a call and a named one is that call; under
    an auto choice text may come first. Parallel calls may be followed by
    text and further calls, and a single call by whitespace only. Beside an
    auto choice, a response schema admits its JSON answer instead of the
    calls. A format whose messages close only where another follows
    (stop_closes) writes the same choices as a turn of messages (_turn). A
    request whose model writes no reasoning (reasoning false;
    Frontend._reasoning_off) lets none come where only the model opens
    it."""
    syntax = chat_format.call_syntax
    if syntax.arguments == "gemma":
        # Gemma 4's notation is no JSON a schema constrains: a strict tool's
        # arguments are any object in it (_gemma_arguments).
        strict_arguments = {}
    elif syntax.arguments == "json":
        strict_arguments = {
            name: _json_arguments(
                _object_root(_strict_tool_schema(policy.schemas[name]))
            )
            for name in policy.strict
        }
    else:
        try:
            strict_arguments = {
                name: _argument_grammar(policy.argument_schemas[name], syntax)
                for name in policy.strict
            }
        except RecursionError:
            # Local references chained deeper than the interpreter's stack
            # can follow, which _check_depth does not see.
            raise APIError(
                400, "tool parameter schemas chain references too deep to read"
            ) from None
    side_grammars = []
    if len(strict_arguments) < len(policy.schemas):
        side_grammars.append(
            {"name": "free_arguments", "lark_grammar": _free_arguments(syntax)}
        )
    closing = (
        f" {_tags(syntax, syntax.arguments_close, syntax.block_close)}"
        if syntax.arguments_close
        else ""
    )
    if syntax.arguments == "json":
        # The call's object closes after its arguments.
        closing = ' "}"'
    calls = []
    for index, name in enumerate(policy.schemas):
        arguments = "free_arguments"
        if name in strict_arguments:
            arguments = f"arguments_{index}"
            side_grammars.append(
                {"name": arguments, "lark_grammar": strict_arguments[name]}
            )
        opening = _function_opening(chat_format, name)
        if syntax.arguments == "json":
            opening += " " + json.dumps(syntax.json_prefix(name))
        rule = f"call_{index}: {syntax.call_tag} {opening} @{arguments}{closing}"
        # A turn of messages sets each call's close after it (_turn).
        calls.append(rule if chat_format.stop_closes else f"{rule} {syntax.call_close}")
    call = "(" + " | ".join(f"call_{index}" for index in range(len(calls))) + ")"
    if chat_format.stop_closes:
        body, rules = _turn(
            chat_format,
            thinking,
            call if calls else None,
            parallel=policy.parallel,
            required=policy.required,
            schema=response_schema,
            reasoning=reasoning,
        )
        main = ["%llguidance {}", f"start: {body}", *rules, *calls]
        main += [WHITESPACE_RULE, _turn_text_rule(chat_format)]
        side_grammars.insert(
            0, {"name": "tool_output", "lark_grammar": "\n".join(main) + "\n"}
        )
        return json.dumps({"grammars": side_grammars}, separators=(",", ":"))
    text, text_rule = _answer_text(chat_format)
    if not calls:
        # tool_choice "none": neither the text nor a JSON answer starts a call.
        body = text if response_schema is None else "answer"
    elif policy.required or response_schema is not None:
        # A call comes first.
        body = f"{call} " + (f"({text} {call})* {text}" if policy.parallel else "WS")
        if not policy.required:
            body = f"(({body}) | answer)"
    else:
        body = f"({text} {call})* {text}" if policy.parallel else f"{text} ({call} WS)?"
    think, think_rule = _reasoning(thinking, chat_format, reasoning)
    main = ["%llguidance {}", f"start: {think}{body}"]
    if response_schema is not None and not policy.required:
        main.append(f"answer: {_answer(response_schema, chat_format)} WS")
    if think_rule is not None:
        main.append(think_rule)
    if text_rule is not None:
        main.append(text_rule)
    main.extend(
        [
            *calls,
            WHITESPACE_RULE,
            _text_rule(syntax.call_tag, chat_format.think_close),
        ]
    )
    side_grammars.insert(
        0, {"name": "tool_output", "lark_grammar": "\n".join(main) + "\n"}
    )
    return json.dumps({"grammars": side_grammars}, separators=(",", ":"))
