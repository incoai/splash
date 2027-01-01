"""Tool and response-format schema normalization and llguidance grammars."""

from __future__ import annotations

import copy
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple
from urllib.parse import unquote

from jsonschema import validators
from jsonschema.exceptions import SchemaError

from .errors import APIError
from .schema_validation import (
    GRAMMAR_BOUND_KEYWORDS,
    MAX_GRAMMAR_BOUND,
    UNENFORCED_KEYWORDS,
    build_validator,
    check_schema,
    grammar_enforces,
    json_objects,
    schema_nodes,
    subschemas,
)

# In characters. Reading strips NAME_SPACE around a name, so none may start or end with it.
MAX_NAME_LENGTH = 256
NAME_SPACE = " \t\n\r"
TAG_NAME_RULE = (
    f"1 to {MAX_NAME_LENGTH} characters in NFC, without <, >, line breaks, "
    "lone surrogates or surrounding whitespace"
)


def is_tag_name(name):
    """Whether `name` reads back from a call's tags as written. A tokenizer may
    normalize text to NFC, and none spells a lone surrogate."""
    return (
        isinstance(name, str)
        and 0 < len(name) <= MAX_NAME_LENGTH
        and name == name.strip(NAME_SPACE)
        and not any(character in name for character in "<>\n\r")
        and not any("\ud800" <= character <= "\udfff" for character in name)
        and unicodedata.is_normalized("NFC", name)
    )


def _letters(name):
    return "".join(filter(str.isalnum, name.casefold()))


# Levels of nested objects and arrays: reading a schema recurses several frames a level.
MAX_SCHEMA_DEPTH = 64

# Bytes of schemas that framing may produce, as pathological schemas expand
# exponentially: one budget for a request's strict tools and one for its others.
MAX_FRAMED_SCHEMA_BYTES = 16 * 1024 * 1024


class ResponsesTool(NamedTuple):
    """How a Responses request names a tool that the model sees by an alias."""

    namespace: str | None
    name: str
    # "function", "tool_search" or "custom", whose input is a function's one string.
    kind: str


@dataclass(frozen=True, kw_only=True)
class ToolPolicy:
    """How a request's tool calls are generated and read."""

    # The parameter schema of each tool a call may name; None where it cannot be read.
    schemas: dict
    required: bool
    parallel: bool
    # The tools whose arguments are generated to their schemas.
    strict: frozenset
    # Whether output needs a grammar; under tool_choice none, it lets no call start.
    constrained: bool
    # By the name the model sees; empty for other APIs.
    responses_tools: dict[str, ResponsesTool] = field(default_factory=dict)
    # Every tool the request declares, whatever a call may name; None for those of schemas.
    declared: frozenset | None = None

    @property
    def names(self):
        return frozenset(self.schemas) if self.declared is None else self.declared

    @cached_property
    def _names_by_case(self):
        names = {}
        for name in self.names:
            names.setdefault(name.casefold(), []).append(name)
        return names

    @cached_property
    def _namespaces(self):
        named = [name.partition(".")[0] for name in self.names if "." in name]
        named += [tool.namespace for tool in self.responses_tools.values()]
        return {namespace.casefold() for namespace in named if namespace}

    def _matches(self, name):
        """The declared tool `name`, or else each that matches it whatever the case."""
        if name in self.names:
            return [name]
        return self._names_by_case.get(name.casefold(), [])

    def declared_name(self, name, namespaces=False):
        """The one declared tool `name` names, or None. With `namespaces`, an unmatched A.B
        is the tool that A or B names, unless they name two or another is in A or ends in both."""
        matches = self._matches(name)
        head, dot, tail = name.partition(".")
        if (
            not matches
            and namespaces
            and dot
            and head.casefold() not in self._namespaces
        ):
            matches = list({*self._matches(head), *self._matches(tail)})
            letters = _letters(name)
            others = self.names.difference(matches)
            if tail and any(_letters(tool).endswith(letters) for tool in others):
                return None
        return matches[0] if len(matches) == 1 else None

    @cached_property
    def argument_schemas(self):
        """Each strict tool's arguments as its grammar generates them. The grammars are
        built together, so one budget bounds them."""
        budget = [MAX_FRAMED_SCHEMA_BYTES]
        return {
            name: tool_argument_schema(_strict_tool_schema(schema), budget)
            for name, schema in self.schemas.items()
            if name in self.strict
        }


def offers_calls(policy):
    return policy is not None and bool(policy.schemas)


class ParameterTypes:
    """The JSON types by which the values of a request's tool calls convert. A schema that
    cannot be read gives none: the request was accepted, so nothing can be refused here."""

    def __init__(self, policy):
        self._policy = policy
        # By tool, read as calls name them; the budget is for the tools that are not strict.
        self._types = {}
        self._budget = [MAX_FRAMED_SCHEMA_BYTES]

    def of(self, name):
        """The types of tool `name`'s declared parameters, and those of any other; for a
        strict one that lists its values, strings among others, the values by their texts."""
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
                    types = schema_types(value, value)
                    if types and "string" in types and len(types) > 1:
                        listed, others = _value_choices(value)
                        if not others:
                            return listed
                    return types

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
    """Refuse a schema nested too deep. Call before anything recurses into it."""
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
        if "$schema" in node and not isinstance(node["$schema"], str):
            raise APIError(400, "$schema must be a string")
        for key in ("$ref", "$dynamicRef", "$recursiveRef"):
            if key not in node:
                continue
            # Draft 4 leaves $ref unchecked, and anything but a string breaks validation.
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


# A model that prefers whitespace, or the zeros of a number past 0, to every token allowed
# next would write it until max_tokens. 64 still take deep pretty printing.
MAX_WHITESPACE = 64
LEAST_NUMBER = 1e-64
WHITESPACE = rf"[ \t\n\r]{{0,{MAX_WHITESPACE}}}"
WHITESPACE_RULE = f"WS: /{WHITESPACE}/"


def _restate_bounds(node):
    """State the bounds of `node` so that a number within them may end in 0: LLGuidance
    1.11.0 lets none past an exclusive bound, nor one below zero in a range across it."""
    if node.get("type") == "integer":
        return
    step = _keyword(node, "multipleOf", float, None)
    limits = []
    for sign, name in ((1, "Minimum"), (-1, "Maximum")):
        inclusive, exclusive = name.lower(), f"exclusive{name}"
        if isinstance(draft4 := node.get(exclusive), bool):
            del node[exclusive]
            if draft4 and inclusive in node:
                node[exclusive] = node.pop(inclusive)
        least, past = (
            sign * _keyword(node, keyword, (int, float), -sign * math.inf)
            for keyword in (inclusive, exclusive)
        )
        if 0 <= past < 1e15:
            del node[exclusive]
            # Two doubles on, as LLGuidance may read a bound one off: below 1e15 no integer.
            past = math.nextafter(past, math.inf, steps=2)
            least = max(least, past, LEAST_NUMBER)
        elif step and least % 1:
            # By steps of 0.25 it writes 2.5 as 2.50 alone, which a bound of 2.5 refuses.
            least = math.nextafter(least, -math.inf, steps=2)
        if least > -math.inf:
            node[inclusive] = sign * least
        limits.append(max(least, past))
    if max(limits) > -math.inf and limits[0] < 0 and limits[1] <= 0:
        sides = [{"type": "number", "maximum": -LEAST_NUMBER}, {"minimum": 0}]
        node["allOf"] = [*_keyword(node, "allOf", list, []), {"anyOf": sides}]


def _grammar_compatible_schema(schema):
    """The constraints of `schema` the grammar compiler takes."""
    output = copy.deepcopy(schema)
    for node in subschemas(output):
        # The compiler ignores it, but fails where it stands beside a $ref in a cycle.
        node.pop("propertyNames", None)
        pattern = node.pop("pattern", None)
        if isinstance(pattern, str) and grammar_enforces("pattern", pattern):
            node["pattern"] = pattern
        _restate_bounds(node)
    # A local reference can point anywhere, so any object may be compiled as a schema.
    for node in json_objects(output):
        for keyword in GRAMMAR_BOUND_KEYWORDS:
            if not grammar_enforces(keyword, node.get(keyword)):
                del node[keyword]
    if output is True:
        # Any value, with the whitespace between its tokens bounded.
        output = {}
    if isinstance(output, dict):
        output["x-guidance"] = {"lenient": True, "whitespace_pattern": WHITESPACE}
    return output


def _pointer(path):
    """The JSON pointer of `path` in a schema, as a fragment."""
    return "#" + "".join(
        "/" + str(part).replace("~", "~0").replace("/", "~1") for part in path
    )


def _why_unenforced(keyword, node):
    """How the output grammar falls short of `keyword` in `node`; None where it does not or
    the keyword asks nothing."""
    value = node[keyword]
    if keyword == "oneOf":
        several = isinstance(value, list) and len(value) > 1
        return "is enforced only as anyOf by the output grammar" if several else None
    if grammar_enforces(keyword, value):
        return None
    if keyword == "pattern":
        return (
            "uses look-around, a word boundary or a backreference, which the output "
            "grammar does not enforce"
        )
    if keyword in GRAMMAR_BOUND_KEYWORDS:
        return (
            f"is {value}, above {MAX_GRAMMAR_BOUND}, the largest the output grammar "
            "enforces"
        )
    if value in UNENFORCED_KEYWORDS[keyword] or (
        keyword == "if" and not {"then", "else"} & node.keys()
    ):
        return None
    return "is not enforced by the output grammar"


def unenforced_keywords(schema):
    """The keywords of a valid `schema` that the output grammar does not enforce in full,
    each with why."""
    asserted = validators.validator_for(schema).VALIDATORS
    return [
        (keyword, f"{keyword} at {_pointer(path)} {why}")
        for path, node in schema_nodes(schema)
        for keyword in node
        if keyword in asserted and (why := _why_unenforced(keyword, node))
    ]


class BestEffortValidator(NamedTuple):
    """The validator of a schema that is not strict, and the keywords it lets be."""

    validator: object
    unenforced: tuple[str, ...]

    def validate(self, value):
        self.validator.validate(value)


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
# Keywords that say which properties an object takes beyond those it declares.
MORE_PROPERTIES = {"additionalProperties", "unevaluatedProperties", "patternProperties"}


def _extended(node):
    """Whether other schemas apply to the instance `node` describes, so that `node` may
    declare only some of its properties."""
    keys = set(node) - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS
    if keys & IN_PLACE_APPLICATORS or ("$ref" in keys and keys != {"$ref"}):
        return True
    unions = keys & {"anyOf", "oneOf"}
    return bool(unions and keys - unions - {"type"})


def _applied(root):
    """The schemas that apply to `root`'s instances, without definitions that nothing
    refers to. A reference by anchor is read as reaching every definition."""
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
            yield node
            ref = node.get("$ref")
            if not isinstance(ref, str) or not definitions:
                continue
            ref = "#" + unquote(ref[1:])
            if ref.startswith("#/"):
                # A pointer reaches one top-level definition, even when it continues into it.
                pointer = "/".join(ref.split("/", 3)[:3])
                if pointer in definitions:
                    pending.append(definitions.pop(pointer))
            else:
                pending.extend(definitions.values())
                definitions.clear()


def _strict_schema(schema):
    """`schema` closed to undeclared properties and items. If other schemas extend a part
    of it, only the root closes, unless it is extended too or a reference may reuse it."""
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
        keys = set(node)
        # A union or a reference is closed in its alternatives or its target.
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
    """Follow only pure root references: a sibling assertion can change what a target accepts."""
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
    """A strict tool's parameters closed as an object, even if they declare no type."""
    schema = _json_type_names(schema)
    target = _parameter_target(schema)
    if target is True or (
        isinstance(target, dict)
        and not target.keys() - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS
    ):
        return {"type": "object", "additionalProperties": False}
    strict = _strict_schema(schema)
    # Properties behind a pure reference describe an object too. Add its type here, as
    # the target may have other uses.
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
    """`schema` with an untyped root read as an object, as a call's arguments are one. A
    root `$ref` keeps its target's type."""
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
        if fragment in (node.get("$anchor"), node.get("$dynamicAnchor")):
            return node
    raise APIError(400, f"unresolved tool parameter reference: {ref}")


def _referenced(node, root):
    """The schema a local reference of `node` names, or None."""
    try:
        return _lookup_tool_reference(node.get("$ref"), root)
    except APIError:
        return None


def _enumeration(node):
    """The values a schema node lists as an enum or a const, or None."""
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
# The JSON type each lower-case type name stands for, by its own name or an alias.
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
    """A schema's type with aliases replaced by their JSON types, all else as written."""
    if isinstance(kind, list):
        return [
            _spelled_types(item) if isinstance(item, str) else item for item in kind
        ]
    return TYPE_NAMES.get(kind.strip().lower(), kind) if isinstance(kind, str) else kind


def _json_type_names(schema):
    """`schema` with type aliases replaced: a copy where there are any, else itself."""
    if all(
        _spelled_types(node["type"]) == node["type"]
        for node in subschemas(schema)
        if "type" in node
    ):
        return schema
    output = copy.deepcopy(schema)
    for node in subschemas(output):
        if "type" in node:
            node["type"] = _spelled_types(node["type"])
    return output


def _json_type(name):
    """`name` if it is a JSON type's, else None."""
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
    """The JSON types a value of `schema` may take; None where it constrains no type."""
    return _type_reader(root)(schema)


def _type_reader(root):
    """What reads schema_types of schemas within `root`, each shared node once."""
    types = {}

    def read(node):
        if not isinstance(node, dict):
            return frozenset() if node is False else None
        if id(node) not in types:
            # A node met again inside its own reading constrains no type.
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


def _value_text(value):
    """A value as a call's value tags write it: a string as its text, any other as JSON."""
    return value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))


def _value_choices(root):
    """The values that `root` lists, by their texts, and the schemas within it that hold
    its others. A value is among the choices of each keyword that gives some."""
    choices = {}

    def read(node):
        if id(node) in choices:
            return choices[id(node)]
        # A node met again inside its own reading lists nothing.
        choices[id(node)] = {}, {} if node is False else {id(node): node}
        if not isinstance(node, dict):
            return choices[id(node)]
        parts = []
        values = _enumeration(node)
        kind = node.get("type")
        kind = kind[0] if isinstance(kind, list) and len(kind) == 1 else kind
        if values is None and kind in ("null", "boolean"):
            values = [None] if kind == "null" else [True, False]
        if values is not None:
            parts.append(({_value_text(value): value for value in values}, {}))
        members = node.get("anyOf", node.get("oneOf"))
        if isinstance(members, list) and members:
            listed, others = {}, {}
            for member in members:
                member_listed, member_others = read(member)
                listed.update(member_listed)
                others.update(member_others)
            parts.append((listed, others))
        if "$ref" in node:
            parts.append(read(_referenced(node, root)))
        parts += [read(member) for member in _keyword(node, "allOf", list, [])]
        whole = [listed for listed, others in parts if not others]
        asserted = node.keys() - SCHEMA_ANNOTATIONS - SCHEMA_IDENTIFIERS
        if whole:
            listed = whole[0]
            for other in whole[1:]:
                listed = {text: listed[text] for text in listed if text in other}
            choices[id(node)] = listed, {}
        elif len(parts) == 1 and asserted <= {"anyOf", "oneOf", "$ref", "allOf"}:
            listed, others = parts[0]
            # A reference to one schema stays, as it is short.
            if listed or len(others) > 1 or "$ref" not in node:
                choices[id(node)] = listed, others
        return choices[id(node)]

    listed, others = read(root)
    return listed, list(others.values())


def _definitions(schema):
    """The $defs of `schema`; empty where it holds no object there."""
    definitions = schema.get("$defs") if isinstance(schema, dict) else None
    return definitions if isinstance(definitions, dict) else {}


def _schema_with_root(schema, root):
    def local_refs(value):
        for node in subschemas(value):
            ref = node.get("$ref")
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
    """Keyword `key` of `node`, or `default` where it does not hold a `kind`."""
    value = node.get(key, default)
    return value if isinstance(value, kind) else default


def _charge(budget, size):
    """Take `size` from a framing budget, refusing what it cannot hold."""
    budget[0] -= size
    if budget[0] < 0:
        raise APIError(400, "tool parameter schemas are too complex")


def _argument_shape(root, budget):
    """A tool's properties, required names and additionalProperties, with every value a
    field may take. A keyword that holds an unexpected kind of value constrains nothing."""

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
            # True and a value that is not a schema constrain nothing.
            node = {}
        kind = _keyword(node, "type", (str, list), "object")
        names = [kind] if isinstance(kind, str) else kind
        # An unknown type name may stand for an object.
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
    """A strict tool's arguments as its grammar generates them: each value a schema of
    its own, with a copy of the root schema where it refers to the root."""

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


def _unspelled(*tags):
    """Any text that spells none of `tags`."""
    spelled = "|".join(re.escape(tag) for tag in tags)
    return "/(?s:.*)/ & ~" + _lark_regex(f"(?s:.*)({spelled})(?s:.*)")


def _text_rule(*tags):
    """The TEXT lexeme: any text that spells none of `tags`."""
    return "TEXT: " + _unspelled(*tags)


_RAW_VALUE = "/(?s:.*)/"


def _name(syntax):
    """The lexeme of a name the model chooses, one that reads back as written. A name in
    an attribute holds no quote: that ends the attribute, and lexing cannot back off."""
    quoted = syntax.attribute_names or syntax.key_close.startswith('"')
    quote = '"' if quoted else ""
    edge, inside = rf"[^<>{quote} \t\n\r]", rf"[^<>{quote}\n\r]"
    return _lark_regex(rf"{edge}({inside}{{0,{MAX_NAME_LENGTH - 2}}}{edge})?")


def _writes_name(syntax, name):
    """Whether a strict tool's parameter `name` reads back from the syntax's tags: it
    holds neither their marker nor the quote that ends an unescaped attribute."""
    if not is_tag_name(name):
        return False
    if syntax.marker is None:
        return True
    return syntax.marker not in name and syntax.key_close[0] not in name


def _name_markup(syntax, name):
    """The markup that a function's `name` holds and a call of it would write inside
    its own tag, where calls have a marker: the marker itself, or the character a
    name ends at, after which the call would read as another function's."""
    if syntax.marker is None:
        return None
    return next((m for m in (syntax.marker, syntax.name_end) if m in name), None)


def _tags(syntax, *tags):
    """`tags` in a row: as tokens where the tokenizer has them, so that text cannot
    spell them, else as one string."""
    if syntax.tags_are_tokens:
        return " ".join(tag for tag in tags if tag)
    return json.dumps("".join(tags))


def _token(tag, token_id):
    """The token of `tag` as grammars name it: by its text only if that is in <>."""
    return tag if tag.startswith("<") else f"<[{token_id}]>"


def _written(chat_format, text):
    """`text` of the template, its visible tags as their tokens and the rest as text."""
    return " ".join(
        part if part in chat_format.visible_tags else json.dumps(part)
        for part in chat_format.tag_parts(text)
    )


def _function_opening(chat_format, name):
    """What follows the call's tag up to the arguments of a call of tool `name`."""
    syntax = chat_format.call_syntax
    if syntax.tags_are_tokens:
        close = syntax.name_close and _token(syntax.name_close, syntax.name_close_id)
        return " ".join(
            part for part in (syntax.name_open, json.dumps(name), close) if part
        )
    return _written(chat_format, syntax.function_opening(name))


def _key_tags(syntax):
    """The tags around a parameter's name, which is a lexeme of its own: one spanning the
    tags would win over another name that starts like it, and lexing cannot back off.
    The close before a text and before JSON are the same where the template does not
    mark JSON apart."""
    text_close = _tags(syntax, syntax.key_close, syntax.value_open)
    json_close = text_close
    if syntax.json_key_close is not None:
        json_close = _tags(syntax, syntax.json_key_close, syntax.value_open)
    return _tags(syntax, syntax.key_open), text_close, json_close


def _raw_value(syntax, rule):
    """The rules of a raw value with its close: text up to the close's first spelling,
    or where tags are tokens, text that does not spell the close and then its token."""
    if syntax.tags_are_tokens:
        return [f"{rule}: RAW_VALUE {syntax.value_close}"]
    return [f"{rule}[suffix={json.dumps(syntax.value_close)}]: {_RAW_VALUE}"]


def _value_terminals(syntax):
    """The terminal that raw values read where the tags of `syntax` are tokens."""
    if not syntax.tags_are_tokens:
        return []
    spelled = _lark_regex(f"(?s:.*){re.escape(syntax.value_close)}(?s:.*)")
    return [f"RAW_VALUE: {_RAW_VALUE} & ~{spelled}"]


def _json_arguments(schema):
    """The arguments of a call whose syntax writes them as one JSON value of `schema`."""
    return f"%llguidance {{}}\nstart: {_json(schema)}\n"


def _free_arguments(syntax):
    """The arguments of a tool that is not strict: any names with raw text, or any object."""
    if syntax.arguments != "tags":
        return _json_arguments({"type": "object"})
    key_open, text_close, json_close = _key_tags(syntax)
    key_close = text_close
    if json_close != text_close:
        key_close = f"({text_close} | {json_close})"
    rules = [
        "%llguidance {}",
        "start: parameter*",
        f"parameter: {key_open} NAME {key_close} value",
        *_raw_value(syntax, "value"),
        f"NAME: {_name(syntax)}",
        *_value_terminals(syntax),
    ]
    return "\n".join(rules) + "\n"


def _parameter_rules(rule, opening, value_schema, syntax):
    """The rules of a strict tool's parameter from `opening`, its key's opening and name,
    None when no value is possible. Each value follows the key close the template sets
    before it: a text's, or JSON's. Its schema must be self-contained, as framing makes
    it: it is its own reference root."""
    _, text_close, json_close = _key_tags(syntax)
    listed, others = _value_choices(value_schema)
    for types in map(_type_reader(value_schema), others):
        if types is None or "string" in types:
            # A value of no type may be marked as JSON too, and reads so.
            close = text_close
            if types is None and json_close != text_close:
                close = f"({text_close} | {json_close})"
            return [
                f"{rule}: {opening} {close} {rule}_value",
                *_raw_value(syntax, f"{rule}_value"),
            ]
    if any(syntax.value_close in text for text in listed):
        raise APIError(400, "tool parameter enum contains XML framing")
    # Lexing cannot back off from the text of a listed array into another's JSON.
    nested = {
        text: value
        for text, value in listed.items()
        if others and isinstance(value, (list, dict))
    }
    if nested:
        others.append({"enum": list(nested.values())})
    rules = [f"{rule}_empty:"] if "" in listed else []
    # Each choice of value, with whether it is JSON.
    choices = [
        (json.dumps(text) if text else f"{rule}_empty", not isinstance(value, str))
        for text, value in listed.items()
        if text not in nested
    ]
    if others:
        if others[0] is not value_schema:
            value_schema = {
                key: value
                for key, value in value_schema.items()
                if key in SCHEMA_IDENTIFIERS
            } | {"anyOf": others}
        choices.append((_json(value_schema), True))
    if not choices:
        return None
    closing = _tags(syntax, syntax.value_close)
    if text_close == json_close:
        values = " | ".join(choice for choice, _ in choices)
        return [*rules, f"{rule}: {opening} {text_close} ({values}) {closing}"]
    marked = []
    for close, json_values in ((text_close, False), (json_close, True)):
        values = [choice for choice, is_json in choices if is_json == json_values]
        if values:
            marked.append(f"{close} ({' | '.join(values)})")
    return [*rules, f"{rule}: {opening} ({' | '.join(marked)}) {closing}"]


def _argument_grammar(schema, syntax):
    """The arguments of a strict tool: the declared parameters in schema order, each
    required one present, then any others the schema allows."""
    key_open = _key_tags(syntax)[0]
    properties = schema["properties"]
    required = schema["required"]
    written = [json.dumps(syntax.escaped_name(name)) for name in properties]
    rules = []
    sequence = []
    for index, (name, value_schema) in enumerate(properties.items()):
        rule = f"parameter_{index}"
        opening = f"{key_open} {written[index]}"
        if value_schema is not False and not _writes_name(syntax, name):
            raise APIError(400, "invalid tool parameter name")
        parameter_rules = _parameter_rules(rule, opening, value_schema, syntax)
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
        f"{key_open} EXTRA_NAME",
        schema["additionalProperties"],
        syntax,
    )
    if extra_rules is not None:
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


def _reasoning(thinking, chat_format):
    """The reasoning that may come before an answer, as the first item of the start and its
    rule. The rule takes the whitespace after it: an answer alone starts at its first token."""
    close = f"<[{chat_format.think_end_id}]>"
    if thinking:
        return "think ", f"think: TEXT {close} WS"
    if not chat_format.think_start_ids:
        return "", None
    opening = " ".join(f"<[{token}]>" for token in chat_format.think_start_ids)
    return "think? ", f"think: {opening} TEXT {close} WS"


def _json(schema):
    return "%json " + json.dumps(
        _grammar_compatible_schema(schema), separators=(",", ":")
    )


def _answer(schema, chat_format):
    """A JSON answer of `schema`, in the frame the chat format gives an answer's text."""
    answer = _json(schema)
    if chat_format.text_frames:
        opening = _written(chat_format, chat_format.text_frames[0])
        close = _written(chat_format, chat_format.text_close)
        answer = f"{opening} {answer} {close}"
    return answer


def _answer_text(chat_format):
    """The answer's text as a grammar item, and its rule where the format frames it."""
    if not chat_format.text_frames:
        return "TEXT", None
    opening = _written(chat_format, chat_format.text_frames[0])
    close = _written(chat_format, chat_format.text_close)
    return "texts", f"texts: ({opening} TEXT {close})*"


def _turn(chat_format, thinking, call, *, parallel, required, schema, reasoning):
    """The turn of a format whose messages close only where another follows: its messages
    with closes between them, the last with or without. `call` is None if none may start."""
    lead, lead_rule = "", None
    if thinking or not chat_format.reasoning_returns:
        # The reasoning the prompt opened, or one block before the turn.
        lead, lead_rule = _reasoning(thinking, chat_format)
    # The rules the start names, each once, in order.
    rules = []

    def message(name, frame, text="TEXT"):
        """Adds the rule of a message in `frame`, without its close, and returns its name."""
        rule = f"{name}: {_written(chat_format, frame)} {text}"
        if rule not in rules:
            rules.append(rule)
        return name

    answer_frame = chat_format.text_frames[0]
    text_close = _written(chat_format, chat_format.text_close)
    call_close = chat_format.call_syntax.call_close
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

    # Past a call come more messages that each close, and a last one that need not.
    more = f"(pre | {call} {call_close})*" if closed else f"({call} {call_close})*"
    if call is None:
        body = f"({last()})?" if schema is None else last()
    elif required or schema is not None:
        # A call comes after the messages that may precede it.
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
    """Text of a message: it spells neither a tag that opens a message nor a close."""
    tags = (
        chat_format.call_syntax.call_tag,
        chat_format.think_close,
        chat_format.text_close,
    )
    return _text_rule(*dict.fromkeys(tags))


def json_grammar(schema, thinking, *, chat_format, reasoning=True):
    """The output grammar of a request without tools: its answer is JSON of `schema`, or text
    where that is None. A turn of messages holds no reasoning without `reasoning`."""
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
    think, think_rule = _reasoning(thinking, chat_format)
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
    """A request's response schema and its answer's validator. A strict schema is refused if
    the grammar does not enforce it all."""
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
            raise APIError(400, f"unsupported output schema: {found[0][1]}")
        validator = BestEffortValidator(
            validator, tuple(keyword for keyword, _ in found)
        )
    return schema, validator


def _check_tool_schema(name, schema):
    """Refuse a strict tool's schema that nests too deep, refers to another document or
    breaks its meta-schema. Keywords the grammar cannot enforce are left out of it."""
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
    """`declarations`, mappings of names to definitions, as one: each name in the place
    of its first declaration, as its last defines it."""
    merged = {}
    for declared in declarations:
        merged |= declared
    return merged


def declared_tools(lists):
    """The tools of several normalized lists as one list, or None."""
    tools = redeclared(
        {tool["function"]["name"]: tool for tool in listed} for listed in lists
    )
    return list(tools.values()) or None


def normalize_tools(
    tools,
    tool_choice,
    parallel,
    responses_tools=None,
    declarations=(),
    *,
    syntax=None,
):
    """The normalized tools of a request, its own list first and then `declarations`,
    those of its system messages, and its ToolPolicy, None where it offers no tools. With
    `syntax`, the served model's ToolCallSyntax, a function's name holds none of its
    markup and its template takes it: a refused tool would fail every request that
    offers it with the template's error, which may name only part of its name."""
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
            # A tool without a type is a function, the only kind there is.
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
            if syntax is not None and (markup := _name_markup(syntax, name)):
                raise APIError(
                    400,
                    f"tool name {name} must not contain {markup!r}, "
                    "the markup of this model's tool calls",
                )
            if syntax is not None and syntax.refuses_name(name):
                raise APIError(
                    400,
                    f"tool name {name} must not contain "
                    f"{syntax.namespace_separator!r} more than once, "
                    "the separator of this model's tool namespaces",
                )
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
                # A schema that is not strict only gives the types its values convert
                # by, valid or not; one nested too deep to read gives none.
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
        # The prompt keeps every tool; the grammar forces exactly one call of this one.
        schemas = {name: schemas[name]}
        parallel = False
    elif choice not in ("auto", "required"):
        raise APIError(400, "invalid tool_choice")
    strict = frozenset(marked & schemas.keys())
    # A strict tool's schema compiles into its grammar, so its references must resolve.
    for name in strict:
        for node in subschemas(schemas[name]):
            if "$ref" in node:
                _lookup_tool_reference(node["$ref"], schemas[name])
    # A grammar is needed to require a call, to limit calls to one, or for strict arguments.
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
    """The output grammar of constrained tool calls, or of tools beside a response
    schema, whose JSON answer an auto choice admits instead of the calls."""
    syntax = chat_format.call_syntax
    if syntax.arguments != "tags":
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
            # Chained references can recurse too deep although no schema nests that deep.
            raise APIError(
                400, "tool parameter schemas chain references too deep to read"
            ) from None
    side_grammars = []
    if len(strict_arguments) < len(policy.schemas):
        side_grammars.append(
            {"name": "free_arguments", "lark_grammar": _free_arguments(syntax)}
        )
    closing = ""
    if syntax.empty_arguments:
        closing += f" {_tags(syntax, syntax.empty_arguments)}?"
    if syntax.arguments_close:
        closing += f" {_tags(syntax, syntax.arguments_close, syntax.block_close)}"
    if syntax.arguments == "json":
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
        # No tag of the call's own where those around its function open it (DSML's).
        tag = ""
        if syntax.call_tag:
            tag = _token(syntax.call_tag, chat_format.call_open_id) + " "
        rule = f"call_{index}: {tag}{opening} @{arguments}{closing}"
        # A turn of messages sets each call's close itself.
        closes = syntax.call_close and not chat_format.stop_closes
        calls.append(f"{rule} {syntax.call_close}" if closes else rule)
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
    # Text may follow a call only where something closes it.
    more = f"({text} {call})* {text}" if syntax.call_close else f"{call}*"
    think, think_rule = _reasoning(thinking, chat_format)
    lead = None
    if not calls:
        # tool_choice "none": neither the text nor a JSON answer starts a call.
        body = text if response_schema is None else "answer"
    elif syntax.calls_open:
        # One block holds the calls. The text or whitespace before it holds the space
        # the template sets before its opening, and text is lazy, up to the opening,
        # which a greedy lexeme would run into. After the reasoning the generation
        # prompt opened, that whitespace is the reasoning rule's.
        calls_open = syntax.calls_open.lstrip()
        held = f"{call} {_tags(syntax, syntax.call_end)}"
        if policy.parallel:
            held = f"({held})+"
        block = f"{held} {_tags(syntax, syntax.calls_close)} WS"
        if policy.required or response_schema is not None:
            space = "" if thinking else "WS "
            body = f"{space}{_tags(syntax, calls_open)} {block}"
            if not policy.required:
                body = f"(({body}) | answer)"
        else:
            body = f"({text} | lead {block})"
            lead = (
                f"lead[suffix={json.dumps(calls_open)}]: "
                f"{_unspelled(syntax.call_marker, chat_format.think_close)}"
            )
    elif policy.required or response_schema is not None:
        body = f"{call} {more if policy.parallel else 'WS'}"
        if not policy.required:
            body = f"(({body}) | answer)"
    elif policy.parallel:
        body = more if syntax.call_close else f"{text} {more}"
    else:
        body = f"{text} ({call} WS)?"
    main = ["%llguidance {}", f"start: {think}{body}"]
    if response_schema is not None and not policy.required:
        main.append(f"answer: {_answer(response_schema, chat_format)} WS")
    if think_rule is not None:
        main.append(think_rule)
    if text_rule is not None:
        main.append(text_rule)
    if lead is not None:
        main.append(lead)
    main.extend(
        [
            *calls,
            WHITESPACE_RULE,
            _text_rule(syntax.call_marker, chat_format.think_close),
        ]
    )
    side_grammars.insert(
        0, {"name": "tool_output", "lark_grammar": "\n".join(main) + "\n"}
    )
    return json.dumps({"grammars": side_grammars}, separators=(",", ":"))
