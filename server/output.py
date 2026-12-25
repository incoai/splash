"""Incremental model-output parsing, output blocks and final answer validation."""

import bisect
import functools
import json
import math
import re
import threading
from dataclasses import dataclass

from jsonschema.exceptions import ValidationError
from referencing.exceptions import Unresolvable

from . import json_codec
from .errors import APIError
from .schema_validation import SchemaEvaluationError
from .tool_schema import (
    JSON_TYPES,
    MAX_NAME_LENGTH,
    NAME_SPACE,
    ParameterTypes,
    is_tag_name,
    offers_calls,
)

TOOL_ARGUMENT_DELTA_CHARS = 16 * 1024
# A tool_use input in a Messages history is the deepest place: five levels into a request.
MAX_ARGUMENTS_DEPTH = json_codec.MAX_DEPTH - 5
_SURROGATE = re.compile("[\ud800-\udfff]")
# StopSearch holds state for every character of every stop, which this bounds.
MAX_STOP_CHARACTERS = 16 * 1024


@functools.cache
def _marker_prefixes(markers):
    # Longest first, so that hold_partial holds the longest one.
    prefixes = {m[:n] for m in markers for n in range(1, len(m))}
    return tuple(sorted(prefixes, key=len, reverse=True))


def hold_partial(text, *markers):
    """`text` split before its longest end that begins one of `markers`."""
    prefixes = _marker_prefixes(markers)
    if text.endswith(prefixes):
        for prefix in prefixes:
            if text.endswith(prefix):
                return text[: -len(prefix)], prefix
    return text, ""


# Set after the first character of a tag spelled without the tag's own token, so that
# readers take it as text. A noncharacter, which no text sent to a client holds.
SPELLED_TAG_MARK = "﷐"


def _marked(text):
    return text[0] + SPELLED_TAG_MARK + text[1:]


@functools.cache
def _spelling(tags):
    return re.compile("|".join(map(re.escape, sorted(tags, key=len, reverse=True))))


class TagMarker:
    """Marks each tag that the model spelled with other tokens than the tag's own, as text
    arrives in pieces. An end that may begin a tag is held until more text decides it."""

    def __init__(self, tags):
        self.tags = tuple(tags)
        self.held = ""

    def put(self, text, tag=False):
        """What the next piece lets out, marked. `tag`: `text` is that of a tag's own token."""
        held, self.held = self.held, ""
        if tag or not self.tags:
            return (held and _marked(held)) + text
        text, self.held = hold_partial(
            _spelling(self.tags).sub(lambda match: _marked(match[0]), held + text),
            *self.tags,
        )
        return text

    def flush(self):
        """The end held at the output's end, as it is."""
        text, self.held = self.held, ""
        return text


def unmark(value):
    """`value`, a text or a call's delta, without the marks TagMarker sets."""
    if isinstance(value, str):
        return value.replace(SPELLED_TAG_MARK, "")
    if isinstance(value, dict):
        return {key: unmark(item) for key, item in value.items()}
    return value


def _unmarked(events):
    return [(kind, text) for kind, value in events if (text := unmark(value))]


class StopSearch:
    """Finds the first stop sequence in output that arrives in pieces. A Knuth-Morris-Pratt
    state for each stop makes a character's cost independent of the stop's length."""

    def __init__(self, stops):
        self.stops = tuple(stops)
        self._fallbacks = [_prefix_function(stop) for stop in self.stops]
        self._states = [0] * len(self.stops)

    def search(self, text):
        """The stop the output contains first and how many characters before the end of
        `text` it begins, which may be more than `text` holds; None without one."""
        first = None
        for index, (stop, fallback) in enumerate(zip(self.stops, self._fallbacks)):
            state = self._states[index]
            for position, character in enumerate(text):
                while state and stop[state] != character:
                    state = fallback[state - 1]
                if stop[state] == character:
                    state += 1
                if state == len(stop):
                    back = len(text) - position - 1 + len(stop)
                    if first is None or back > first[1]:
                        first = (stop, back)
                    break
            self._states[index] = state
        return first

    @property
    def held(self):
        """The length of the output's longest end that begins a stop."""
        return max(self._states)

    def reset(self):
        """Forget the stops the output's end began, as the text that follows is not searched."""
        self._states = [0] * len(self.stops)


def _prefix_function(text):
    """For each prefix of `text`, the length of its longest proper end that also begins `text`."""
    lengths = [0] * len(text)
    length = 0
    for index in range(1, len(text)):
        while length and text[index] != text[length]:
            length = lengths[length - 1]
        if text[index] == text[length]:
            length += 1
        lengths[index] = length
    return lengths


_NOT_JSON = object()
# Templates that write values through Jinja's string filter spell these as Python does.
_PYTHON_LITERALS = {"True": True, "False": False, "None": None}


def _json_value(text, depth=2):
    """The JSON value `text` spells, or _NOT_JSON if it is not finite, not Unicode or
    nested too deep to send back. `depth` is its level, 1 for the arguments object."""
    try:
        value = json_codec.loads(text)
    except ValueError:
        return _NOT_JSON
    pending = [(value, depth)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, str):
            if _SURROGATE.search(item):
                return _NOT_JSON
        elif isinstance(item, (dict, list)):
            if depth > MAX_ARGUMENTS_DEPTH:
                return _NOT_JSON
            children = [*item, *item.values()] if isinstance(item, dict) else item
            pending.extend((child, depth + 1) for child in children)
    return value


def _arguments_object(text):
    return isinstance(_json_value(text, depth=1), dict)


def convert_value(text, types):
    """A parameter's text as the JSON it spells, if that is of a declared type or no
    declared type is a string; otherwise the text. `types` must hold at least one."""
    value = _json_value(text)
    if value is _NOT_JSON:
        value = _PYTHON_LITERALS.get(text.strip(), _NOT_JSON)
        declared = (
            value is not _NOT_JSON
            and "string" not in types
            and JSON_TYPES[type(value)] in types
        )
        return value if declared else text
    if "string" in types:
        kind = JSON_TYPES[type(value)]
        declared = kind in types or (kind == "integer" and "number" in types)
        return value if declared and kind != "string" else text
    return value


def _call_name(value):
    """The function name in a call's `value`, without the space around it; None where no
    tool could be declared under it."""
    name = value.strip(NAME_SPACE) if isinstance(value, str) else None
    return name if is_tag_name(name) else None


class OutputReader:
    """Reads the model's output, which arrives in pieces, into its reasoning, its text and its
    calls, those as OpenAI argument deltas, and drops the tags that frame them. Reasoning ends
    only at its close: it goes on after a call inside it. Without tools, a call is text."""

    def __init__(
        self,
        chat_format,
        policy,
        request_id,
        thinking=False,
        answering=False,
        structured=False,
        streaming=False,
    ):
        self.format = chat_format
        syntax = self.syntax = chat_format.call_syntax
        self.policy = policy
        offers = offers_calls(policy)
        self.tool_types = ParameterTypes(policy) if offers else None
        self.request_id = request_id
        # The length of the output so far, and what of it is not yet read, after what the prompt
        # wrote of the first message.
        self.length = 0
        self.pending = ""
        if chat_format.text_frames and not thinking:
            self.pending = (
                chat_format.text_frames[0] if answering else chat_format.prompt_opens
            )
        # "opening" while the output may yet start with think_open, which opens its reasoning.
        self.state = (
            "opening"
            if chat_format.think_start_ids
            and not (thinking or chat_format.reasoning_returns)
            else "text"
        )
        self.reasoning = thinking
        # Where the reasoning begins, breaks off for a call or its end, begins again and so on.
        self.reasoning_bounds = [0] if thinking else []
        # Its last whitespace after a call, sent with more of its text and dropped before its close.
        self.reasoning_space = []
        # Whether the newlines after its close are still to be dropped (think_newlines).
        self.separator = False
        # The text of the open call of the "object" kind after its opening, in the pieces it came in.
        self.object_text = []
        # The tags that text may meet in the reasoning, in the answer and, where the answer
        # is messages, between and in those that are no calls.
        call_open = (syntax.call_open,) if offers else ()
        close = (chat_format.think_close,)
        self.reasoning_tags = close + (
            call_open if chat_format.calls_in_reasoning else ()
        )
        self.answer_tags = close + call_open
        self.message_tags = ()
        if chat_format.text_frames:
            self.message_tags = (
                *chat_format.frames,
                chat_format.text_close,
                syntax.call_tag,
            )
        # What follows call_tag in the frames; the model may write a name in between.
        self.kinds = tuple(
            frame.removeprefix(syntax.call_tag) for frame in chat_format.frames
        )
        # Whether the output is in a message that opened as a call, which is text if it is none.
        self.in_call_message = False
        # text_break sets two messages' texts apart: owed once a frame opens after text.
        self.texted = self.owes_break = False
        # Whether the answer may yet be one JSON value, whose strings may hold any tag.
        self.structured = structured
        # Whitespace that starts the answer or follows a call waits for visible text: between two
        # texts it goes out with the later one, elsewhere it only frames calls and is dropped.
        self.space = []
        self.text_visible = not offers
        self.text_sent = False
        # A call streams once its arguments begin as an object, or else is held until it closes.
        self.streaming = streaming
        self.call_streams = False
        # The open call's text from its opening on: one that is not returned is text as written.
        self.call_text = []
        self.rejected = False
        self.rejections = []
        self.calls = []
        # The open call: function_name is the declared tool it names, else its name as written.
        self.call_id = None
        self.function_name = None
        self.written_name = None
        self.arguments_read = False
        # The types of its declared parameters, and those of any other.
        self.parameter_types = {}
        self.other_types = None
        self.parameter_names = set()
        self.argument_fragments = []
        self.parameter_count = 0
        # The open parameter, None while its value is dropped.
        self.parameter_name = None
        self.value_types = None
        self.value_streams = False
        self.value_started = False
        self.value_parts = []

    def reasoning_tokens(self, text_starts):
        """How many tokens began in the reasoning, by where in the output each one's text starts."""
        # Reasoning that is still open ends with the output.
        bounds = [*self.reasoning_bounds, math.inf]
        return sum(
            bisect.bisect_left(text_starts, end)
            - bisect.bisect_left(text_starts, begin)
            for begin, end in zip(bounds[::2], bounds[1::2])
        )

    def _note_reasoning_bound(self):
        """Note that the reasoning begins or breaks off where the pending text starts."""
        self.reasoning_bounds.append(self.length - len(unmark(self.pending)))

    def _emit_text(self, text, events):
        """Text outside calls, as the reasoning's or the answer's."""
        if self.reasoning:
            after_call = self.format.calls_in_reasoning and self.calls
            said = text.rstrip() if after_call else text
            if said:
                shown = "".join([*self.reasoning_space, said])
                events.append(("reasoning_content", shown))
                self.reasoning_space = []
            if len(said) < len(text):
                self.reasoning_space.append(text[len(said) :])
            return
        if self.separator:
            text = text.lstrip("\n")
            self.separator = not text
        if not text:
            return
        if not self.in_call_message:
            if self.owes_break:
                text, self.owes_break = self.format.text_break + text, False
            self.texted = True
        self.space.append(text)
        self.text_visible = self.text_visible or bool(text.strip())
        if self.text_visible:
            self._emit_space(events)

    def _emit_space(self, events):
        if self.space:
            events.append(("content", "".join(self.space)))
            self.space = []
            self.text_sent = True

    def _emit_argument(self, fragment, events):
        # A held call sends nothing until it has closed and been read as one.
        self.argument_fragments.append(fragment)
        if self.call_streams:
            self._stream_arguments(fragment, events)

    def _start_call(self, events):
        """Stream the open call from here on, starting with the arguments read so far."""
        if not self.text_sent:
            # Whitespace before the first text only framed the calls.
            self.space = []
        header = {
            "index": len(self.calls),
            "id": self.call_id,
            "type": "function",
            "function": {"name": self.function_name},
        }
        events.append(("tool", header))
        self.call_streams = True
        self._stream_arguments("".join(self.argument_fragments), events)

    def _stream_arguments(self, text, events):
        """Send `text` in deltas short enough for one SSE frame each."""
        for start in range(0, len(text), TOOL_ARGUMENT_DELTA_CHARS):
            function = {"arguments": text[start : start + TOOL_ARGUMENT_DELTA_CHARS]}
            events.append(("tool", {"index": len(self.calls), "function": function}))

    def _open_call(self):
        """Take the call's opening that begins the pending text."""
        if self.reasoning:
            self._note_reasoning_bound()
        self.call_text = [self.pending]
        self.pending = self.pending[len(self.syntax.call_open) :]
        self.call_streams = False
        self.argument_fragments = []
        self.structured = False
        self.object_text = []
        self.state = "object" if self.syntax.arguments == "object" else "name"

    def _not_a_call(self, events):
        """Read an opening that began no call as text, and what follows it again."""
        opening = self.syntax.call_open
        self.pending = "".join(self.call_text)[len(opening) :]
        self.call_text = []
        self.state = "text"
        if self.reasoning:
            self.reasoning_bounds.pop()
        self._emit_text(opening, events)

    def _function(self, name):
        """The declared tool that `name` names, else the name as written."""
        return self.policy.declared_name(name, self.syntax.namespaces) or name

    def _begin_call(self, name, events):
        # An opening without a usable name is text, except a blank header that a call's
        # JSON object may name once it closes.
        syntax = self.syntax
        written = _call_name(name)
        if written is None and (name.strip(NAME_SPACE) or syntax.arguments != "json"):
            self._not_a_call(events)
            return
        self.parameter_count = 0
        self.parameter_names = set()
        self.written_name = written or ""
        self._name_call(self.written_name)
        self.call_id = f"call_{self.request_id}_{len(self.calls)}"
        self.arguments_read = False
        if syntax.arguments == "json":
            self.state = "body_open"
        elif not syntax.block_open:
            self.state = "opened"
        elif self.written_name in self.policy.names:
            self._open_arguments(events)
        else:
            # A message to a declared tool's own name is a call; one to any other name
            # only if its block opens after the name.
            self.state = "header"

    def _name_call(self, name):
        self.function_name = self._function(name)
        self.parameter_types, self.other_types = self.tool_types.of(self.function_name)

    def _invoked_name(self):
        """The name in the block's invoke tag: "" if none is whole, None while it may yet be."""
        tag, close = self.syntax.invoke_open, self.syntax.invoke_close.rstrip()
        text = self.pending.lstrip(NAME_SPACE)
        if tag.startswith(text):
            return None
        name, closed, _ = text.removeprefix(tag).partition(close)
        if "<" in name or len(name) >= MAX_NAME_LENGTH + len(close):
            return ""
        return self.syntax.read_name(name.strip(NAME_SPACE)) if closed else None

    def _open_arguments(self, events):
        self.state = "arguments"
        if self.streaming:
            # Arguments written here are an object from their start.
            self._start_call(events)
        self._emit_argument("{", events)

    def _key(self, name):
        separator = "," if self.parameter_count else ""
        self.parameter_count += 1
        return f"{separator}{json_codec.dumps(name)}:"

    def _begin_parameter(self, name, events):
        name = self.syntax.read_name(name.strip(NAME_SPACE))
        # A repeated parameter keeps its first value; one without a name keeps none.
        kept = name and name not in self.parameter_names
        self.parameter_names.add(name)
        self.parameter_name = name if kept else None
        self.value_types = self.parameter_types.get(name, self.other_types)
        # An untyped value or a string streams as its text; any other converts at its end.
        self.value_streams = not self.value_types or self.value_types == {"string"}
        self.value_started = False
        self.value_parts = []
        if self.value_streams and self.parameter_name is not None:
            self._emit_argument(self._key(name) + '"', events)
        self.state = "value"

    def _put_value(self, text, events):
        if self.parameter_name is None:
            return
        if not self.value_started:
            if not text:
                return
            self.value_started = True
            text = text.removeprefix(self.syntax.value_open)
        if not text:
            return
        if self.value_streams:
            self._emit_argument(json_codec.dumps(text)[1:-1], events)
        else:
            self.value_parts.append(text)

    def _end_parameter(self, text, events):
        if self.parameter_name is not None:
            if not self.value_started:
                self.value_started = True
                text = text.removeprefix(self.syntax.value_open)
            self._put_value(text, events)
            if self.value_streams:
                self._emit_argument('"', events)
            else:
                value = convert_value("".join(self.value_parts), self.value_types)
                self._emit_argument(
                    self._key(self.parameter_name) + json_codec.dumps(value), events
                )
        self.parameter_name = None
        self.value_parts = []
        self.state = "arguments"

    def _end_body(self, text, events):
        """End a call of the "json" kind, `text` the rest of its object. An object laid out
        unlike the template's is read whole, and kept as written where it holds no arguments."""
        if self.state == "body_arguments":
            text = text.rstrip()
            self._emit_argument(text.removesuffix("}"), events)
        else:
            try:
                value = json_codec.loads(text)
            except ValueError:
                value = None
            key = self.syntax.json_arguments_key
            arguments = value.get(key) if isinstance(value, dict) else None
            if isinstance(arguments, dict):
                text = json_codec.dumps(arguments)
            # A call whose header names no function is named by its object.
            named = (
                _call_name(value.get(self.syntax.json_name_key))
                if isinstance(value, dict)
                else None
            )
            if not self.written_name and named is not None:
                self.function_name = self._function(named)
            self._emit_argument(text.strip() or "{}", events)
        self._finish_call(events)

    def _finish_call(self, events):
        """Close the open call. One that was held is returned if it names a function and
        its arguments are a JSON object; otherwise it is text."""
        if self.syntax.arguments == "tags":
            self._emit_argument("}", events)
        arguments = "".join(self.argument_fragments)
        readable = _arguments_object(arguments)
        if not readable:
            self.rejections.append("invalid_arguments")
        self.rejected = not (self.call_streams or (readable and self.function_name))
        if not self.rejected:
            if not self.call_streams:
                self._start_call(events)
            self._keep_call(arguments)
            self.text_visible = False
        self.state = "closing"

    def _keep_call(self, arguments):
        function = {"name": self.function_name, "arguments": unmark(arguments)}
        self.calls.append(
            {"id": self.call_id, "type": "function", "function": function}
        )

    def _leave_call(self, events):
        """Go on with the text after a call that has closed. A rejected call is text itself."""
        self.state = "text"
        if self.reasoning:
            self._note_reasoning_bound()
        if self.rejected:
            text = "".join(self.call_text)
            self._emit_text(text[: len(text) - len(self.pending)], events)
        self.call_text = []

    def _next_tag(self, *tags):
        """The tag of `tags` that the pending text spells first, the longest one there, and where."""
        found = [
            (index, -len(tag), tag)
            for tag in tags
            if (index := self.pending.find(tag)) >= 0
        ]
        index, _, tag = min(found) if found else (-1, 0, None)
        return index, tag

    @property
    def _reads_messages(self):
        """Whether a message may open or close here: in the answer's and between messages, not
        in the reasoning or a call's."""
        return bool(self.message_tags) and not (self.reasoning or self.in_call_message)

    def _text_tags(self):
        """The tags that the text here may meet; one of any other kind is text."""
        if self.reasoning:
            return self.reasoning_tags
        return self.message_tags if self._reads_messages else self.answer_tags

    def _read_text(self, events):
        """Read the text outside calls through its next tag; False if that is yet to come."""
        tags = self._text_tags()
        start, tag = self._next_tag(*tags)
        if tag is None:
            text, rest = hold_partial(self.pending, *tags)
        else:
            text, rest = self.pending[:start], self.pending[start:]
        if self.structured and not self.reasoning and text.strip():
            # An answer that starts with text and not with a call is one JSON value.
            self.structured, self.answer_tags = False, ()
            return True
        self._emit_text(text, events)
        self.pending = rest
        if tag is None:
            return False
        self.separator = False
        if self._reads_messages:
            return self._read_message_tag(tag)
        if tag == self.syntax.call_open:
            self._open_call()
            return True
        # The reasoning's close, or a stray one, which is dropped.
        if self.reasoning:
            self._note_reasoning_bound()
            self.separator = self.format.think_newlines
        self.reasoning = self.in_call_message = False
        self.pending = rest[len(tag) :]
        return True

    def _read_message_tag(self, tag):
        """Take `tag`, which begins the pending text between messages or in the answer's; False
        if the text that tells which tag it is must come first."""
        call_tag = self.syntax.call_tag
        if tag == call_tag:
            # A name before a frame's kind is dropped, once it is whole.
            end = self.pending.find("<", len(tag), len(tag) + MAX_NAME_LENGTH + 1)
            if end < 0:
                if len(self.pending) <= len(tag) + MAX_NAME_LENGTH:
                    return False
            else:
                rest = self.pending[end:]
                if any(
                    len(rest) < len(kind) and kind.startswith(rest)
                    for kind in self.kinds
                ):
                    return False
                if any(rest.startswith(kind) for kind in self.kinds):
                    self.pending = tag + rest
                    return True
        # A tag that begins a longer one waits for the text that tells them apart.
        if any(
            len(longer) > len(tag) and longer.startswith(self.pending)
            for longer in self.message_tags
        ):
            return False
        if tag == call_tag:
            self.in_call_message = True
            return True
        self.pending = self.pending[len(tag) :]
        if tag == self.format.think_open:
            self.reasoning = True
            self._note_reasoning_bound()
        elif tag in self.format.text_frames:
            self.owes_break = self.texted
        return True

    def put(self, text):
        """The events of the next piece of output."""
        self.pending += text
        self.length += len(text) - text.count(SPELLED_TAG_MARK)
        if self.call_text:
            self.call_text.append(text)
        events = []
        self._read(events)
        return _unmarked(events)

    def _read(self, events):
        """Read the pending text as far as it can be told apart: the method of each state takes
        one step, or returns False where the text that decides it is yet to come."""
        while self.pending and getattr(self, f"_read_{self.state}")(events):
            pass

    def _object_call(self):
        """The function the open call of the "object" kind names, None where
        it names none, and its arguments, None where they are in doubt.

        The model may leave out the name's close, or spell it, before a whole
        object, and the arguments of a call that has none; both are read for
        a declared tool alone, whose name shows the text is a call. Line
        breaks and tabs a string holds unescaped can only be its own. Nothing
        else is mended: a quote, a backslash or a brace that is missing, or
        text after the object, leaves open where a string ends, and a guess
        could run a command the model did not write."""
        text = "".join(self.object_text)
        close = self.syntax.name_close
        header, written, body = text.partition(close)
        if not written:
            spelled = close[0] + SPELLED_TAG_MARK + close[1:]
            header, _, body = text.partition("{" if "{" in text else spelled)
            body = "{" * ("{" in text) + body
            header = header.strip(NAME_SPACE).removesuffix(spelled)
        name = _call_name(header)
        declared = name and self.policy.declared_name(name)
        if not written and not declared:
            words = text.split(None, 1)
            return self.policy.declared_name(words[0]) if words else None, None
        arguments = body.strip() or "{}"
        if close in arguments:
            arguments = None
        elif not _arguments_object(arguments):
            try:
                value = json.loads(arguments, strict=False)
                arguments = json.dumps(value, ensure_ascii=False)
            except (ValueError, RecursionError):
                arguments = None
            if arguments is not None and not _arguments_object(arguments):
                arguments = None
        return declared or name, arguments

    def _end_object(self, events):
        """End a call of the "object" kind. One whose arguments are in doubt
        is returned without them where its tool requires some, so that the
        client refuses it and the model writes it again, and is the text the
        model wrote for any other tool, which could run without them."""
        name, arguments = self._object_call()
        if name is not None and arguments is None:
            self.rejections.append("invalid_arguments")
            schema = self.policy.schemas.get(name)
            if isinstance(schema, dict) and schema.get("required"):
                arguments = "{}"
        if name is None or arguments is None:
            self._not_a_call(events)
            return
        self.function_name = name
        # Some Mistral clients keep only the first 9 alphanumeric characters.
        # Separate the index from the request with a letter they retain.
        self.call_id = f"{len(self.calls)}x{self.request_id}"
        self.argument_fragments = [arguments]
        self._finish_call(events)

    def _read_object(self, events):
        # Nothing closes a bare object's call: it ends where the next call
        # opens or the output ends, and is read whole there.
        call_open = self.syntax.call_open
        end = self.pending.find(call_open)
        if end < 0:
            ready, self.pending = hold_partial(self.pending, call_open)
            self.object_text.append(ready)
            return False
        self.object_text.append(self.pending[:end])
        self.pending = self.pending[end:]
        self._end_object(events)
        return True

    def _read_opening(self, events):
        think_open = self.format.think_open
        if self.pending.startswith(think_open):
            self.pending = self.pending[len(think_open) :]
            self.reasoning = True
            self._note_reasoning_bound()
        elif think_open.startswith(self.pending):
            return False
        self.state = "text"
        return True

    def _read_name(self, events):
        # The character that ends the name stays, as it may begin a tag. One too long is none.
        end = self.pending.find(self.syntax.name_end, 0, MAX_NAME_LENGTH + 1)
        if end < 0 and len(self.pending) <= MAX_NAME_LENGTH:
            return False
        name = self.pending[: max(end, 0)]
        self.pending = self.pending[len(name) :]
        self._begin_call(name, events)
        return True

    def _read_opened(self, events):
        """An opening was only quoted if the reasoning ends or another call opens before its
        first argument or its close."""
        arguments = self.syntax.argument_tags
        tags = (*arguments, *self._text_tags())
        start, tag = self._next_tag(*tags)
        if tag is None:
            self.pending = hold_partial(self.pending, *tags)[1]
            return False
        if tag in arguments:
            self.pending = self.pending[start:]
            self._open_arguments(events)
        else:
            self._not_a_call(events)
        return True

    def _read_header(self, events):
        """The name's close and the block's opening make the message a call. Otherwise it is
        text, header included, and nothing of a call has streamed."""
        close = self.syntax.header_close
        if not self.pending.startswith(close):
            if close.startswith(self.pending):
                return False
            self._not_a_call(events)
            return True
        self.pending = self.pending[len(close) :]
        if self.syntax.invoke_open:
            self.state = "invoke"
        else:
            self._open_arguments(events)
        return True

    def _read_invoke(self, events):
        if (name := self._invoked_name()) is None:
            return False
        if self.policy.declared_name(name, self.syntax.namespaces) is not None:
            self._name_call(name)
        self._open_arguments(events)
        return True

    def _read_body_open(self, events):
        # A header that names no function must close; the call's object then names it.
        close = self.syntax.name_close
        if len(self.pending) < len(close) and close.startswith(self.pending):
            return False
        if (
            not self.written_name or self.syntax.arguments == "object"
        ) and not self.pending.startswith(close):
            self._not_a_call(events)
            return True
        self.pending = self.pending.removeprefix(close)
        if self.syntax.arguments == "object":
            self.state = "object"
            self.object_depth = 0
            self.quoted = self.escaped = False
        else:
            self.state = "body_prefix"
        return True

    def _read_object(self, events):
        # A bare object ends at its matching brace, even when a parallel call follows it without a separator.
        if not self.object_depth:
            self.pending = self.pending.lstrip()
            if not self.pending:
                return False
            if not self.pending.startswith("{"):
                self._not_a_call(events)
                return True
            if self.streaming:
                self._start_call(events)
        for i, char in enumerate(self.pending):
            if self.escaped:
                self.escaped = False
            elif char == "\\" and self.quoted:
                self.escaped = True
            elif char == '"':
                self.quoted = not self.quoted
            elif not self.quoted and char == "{":
                self.object_depth += 1
            elif not self.quoted and char == "}":
                self.object_depth -= 1
                if not self.object_depth:
                    self._emit_argument(self.pending[: i + 1], events)
                    self.pending = self.pending[i + 1 :]
                    self._finish_call(events)
                    return True
        self._emit_argument(self.pending, events)
        self.pending = ""
        return False

    def _read_body_prefix(self, events):
        """Arguments stream if the object is laid out as the template writes it; any other is
        read whole at the call's close."""
        prefix = self.syntax.json_prefix(self.written_name)
        if self.pending.startswith(prefix):
            self.pending = self.pending[len(prefix) :]
            self.state = "body_arguments"
        elif prefix.startswith(self.pending):
            return False
        else:
            self.state = "body"
        return True

    def _read_body_arguments(self, events):
        if self.streaming and self.function_name and not self.arguments_read:
            # A streaming call starts once its arguments begin as an object, else it is held.
            first = self.pending.lstrip()
            if not first:
                return False
            self.arguments_read = True
            if first.startswith("{"):
                self._start_call(events)
        if self._read_body(events):
            return True
        # A last "}" may be the object's own close, so it waits for the text after it.
        ready, held = hold_partial(self.pending, self.syntax.call_close)
        close = len(ready.rstrip()) - 1
        if close >= 0 and ready[close] == "}":
            ready, held = ready[:close], ready[close:] + held
        if ready:
            self._emit_argument(ready, events)
        self.pending = held
        return False

    def _read_body(self, events):
        end = self.pending.find(self.syntax.call_close)
        if end < 0:
            return False
        self._end_body(self.pending[:end], events)
        self.pending = self.pending[end:]
        return True

    def _read_arguments(self, events):
        # Text between parameters is dropped, but for a tag it may begin.
        tags = self.syntax.argument_tags
        start, tag = self._next_tag(*tags)
        if tag is None:
            self.pending = hold_partial(self.pending, *tags)[1]
            return False
        if tag != self.syntax.call_close:
            start += len(tag)
        self.pending = self.pending[start:]
        if tag == self.syntax.key_open:
            self.state = "parameter"
        else:
            self._finish_call(events)
        return True

    def _read_parameter(self, events):
        # A name that meets another tag of the call before its close is dropped.
        syntax = self.syntax
        end, tag = self._next_tag(
            syntax.key_close, syntax.value_close.strip(), *syntax.argument_tags
        )
        if tag is None:
            # The end of a name too long is enough to drop it.
            self.pending = self.pending[-MAX_NAME_LENGTH - len(syntax.key_close) :]
            return False
        if tag != syntax.key_close:
            self.state = "arguments"
            return True
        name = self.pending[:end] if end <= MAX_NAME_LENGTH else ""
        self.pending = self.pending[end + len(tag) :]
        self._begin_parameter(name, events)
        return True

    def _read_value(self, events):
        syntax = self.syntax
        if (
            not self.value_started
            and len(self.pending) < len(syntax.value_open)
            and syntax.value_open.startswith(self.pending)
        ):
            return False
        start, tag = self._next_tag(*syntax.value_ends)
        if tag is None:
            text, self.pending = hold_partial(self.pending, *syntax.value_ends)
            self._put_value(text, events)
            return False
        self._end_parameter(self.pending[:start], events)
        # The tag after the close, if any, stays for the arguments to read.
        closes = (each for each in syntax.value_closes if tag.startswith(each))
        self.pending = self.pending[start + len(next(closes, "")) :]
        return True

    def _read_closing(self, events):
        # The close of the arguments' block, if any, and the call's own close may follow.
        rest = self.pending.lstrip(NAME_SPACE)
        block, close = self.syntax.block_close, self.syntax.call_close
        if block and rest.startswith(block):
            self.pending = rest[len(block) :]
            return True
        if rest.startswith(close):
            self.pending = rest[len(close) :]
            self.in_call_message = False
        elif close.startswith(rest) or (block and block.startswith(rest)):
            return False
        self._leave_call(events)
        return True

    @property
    def in_call(self):
        """Whether the output so far ends inside a call, past its opening."""
        if self.state == "object":
            # Its object may be whole, with nothing after it yet.
            whole = "".join(self.object_text).rstrip().endswith("}")
            return not whole or self._object_call()[1] is None
        return self.state not in ("opening", "text", "closing")

    def _end_in_call(self, events):
        """Take one step to the close of the call that the output ended in."""
        if self.state == "object":
            self.object_text.append(self.pending)
            self.pending = ""
            self._end_object(events)
        elif self.state == "name":
            name, self.pending = self.pending, ""
            self._begin_call(name, events)
        elif self.state == "header" or (
            self.state == "body_open"
            and (not self.written_name or self.syntax.arguments == "object")
        ):
            self._not_a_call(events)
        elif self.state == "object":
            self._finish_call(events)
        elif self.state in ("opened", "invoke"):
            self._open_arguments(events)
        elif self.state == "value":
            self.pending = ""
            self._end_parameter("", events)
        elif self.state in ("arguments", "parameter"):
            self.pending = ""
            self._finish_call(events)
        else:
            text = self.pending if self.state in ("body_arguments", "body") else ""
            self.pending = ""
            self._end_body(text, events)

    def finish(self, at_length=False, stopped=False):
        """The events still owed. Output cut `at_length` or `stopped` by a stop sequence drops
        a held call and ends a streamed one incomplete, and in_call stays true; other output
        closes its open call."""
        events = []
        cut = at_length or stopped
        if self.state == "opening":
            self.state = "text"
        elif self._reads_messages and self.pending.startswith(self.syntax.call_tag):
            # Output that ends in a message's header: one that names nothing is dropped, and
            # one that names something is a call's opening.
            self.in_call_message = self._names_something(self.pending)
            if not self.in_call_message:
                self.pending = ""
        elif self.state == "opened" and self.reasoning and cut:
            self._not_a_call(events)
        self._read(events)
        while self.in_call and not cut:
            self._end_in_call(events)
            self._read(events)
        if self.state == "object" and not self.in_call:
            # A whole object with nothing after it.
            self._end_in_call(events)
            self._read(events)
        if self.in_call:
            self.pending = ""
            self.rejections.append("cut")
            if self.call_streams:
                # What was streamed cannot be retracted: the call ends incomplete.
                self._keep_call("".join(self.argument_fragments))
        elif self.state == "closing":
            self.pending = ""
            self._leave_call(events)
        # The limit drops a tag of the answer that it cut.
        cut_tag = at_length and any(
            tag.startswith(self.pending) for tag in self._text_tags()
        )
        if self.reasoning or not cut_tag:
            self._emit_text(self.pending, events)
        if not (self.calls or self.in_call):
            self._emit_space(events)
        return _unmarked(events)

    def _names_something(self, header):
        """Whether `header`, the start of a message, holds more than a frame's or a call's does."""
        opening = self.syntax.call_open
        name = header.removeprefix(self.syntax.call_tag)
        name = name.removeprefix(self.syntax.name_open).split("<", 1)[0]
        return bool(name.strip(NAME_SPACE)) and not any(
            tag.startswith(header) for tag in (*self.message_tags, opening)
        )


# Why a call was not returned whole. Naming an unknown tool is no reason: a client answers
# such a call with an error and the model goes on, while text in its place ends the turn.
REJECTED_CALL_REASONS = ("invalid_arguments", "cut")
_REJECTED_CALL_WORDS = {
    "invalid_arguments": "arguments not a JSON object",
    "cut": "cut before its close",
}


class Counts:
    """Counts by name, from several threads; `names` are reported from 0 on."""

    def __init__(self, names=()):
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(names, 0)

    def add(self, names):
        with self._lock:
            for name in names:
                self._counts[name] = self._counts.get(name, 0) + 1

    def stats(self):
        with self._lock:
            return dict(self._counts)


def rejected_calls_line(reasons):
    """The part of a log line that says which calls were not returned."""
    counts = {reason: reasons.count(reason) for reason in REJECTED_CALL_REASONS}
    return " · ".join(
        f"{count} {_REJECTED_CALL_WORDS[reason]}"
        for reason, count in counts.items()
        if count
    )


@dataclass(slots=True)
class Block:
    """One block of output: the reasoning, a run of text or a tool call."""

    kind: str  # "reasoning", "text", "tool" or, in Responses alone, "compaction"
    # The text streamed into the block, or a call's argument fragments.
    parts: list[str]
    call_id: str | None = None
    name: str | None = None
    # "completed" or "incomplete" once the block closes.
    status: str = "in_progress"

    @property
    def text(self):
        return "".join(self.parts)


class BlockSequencer:
    """Output as blocks in order, one open at a time; each callback receives a block and
    its position. The break between two messages' texts begins no block."""

    def __init__(self, on_open=None, on_delta=None, on_close=None, chat_format=None):
        self.on_open = on_open
        self.on_delta = on_delta
        self.on_close = on_close
        self.text_break = "" if chat_format is None else chat_format.text_break
        self.blocks = []
        self.open = None

    def _start(self, block):
        self._close("completed")
        self.blocks.append(block)
        self.open = block
        if self.on_open is not None:
            self.on_open(len(self.blocks) - 1, block)

    def _append(self, text):
        self.open.parts.append(text)
        if self.on_delta is not None:
            self.on_delta(len(self.blocks) - 1, self.open, text)

    def _close(self, status):
        block, self.open = self.open, None
        if block is None:
            return
        block.status = status
        if self.on_close is not None:
            self.on_close(len(self.blocks) - 1, block)

    def text(self, field, text):
        """Collected text, in field "reasoning_content" or "content"."""
        kind = "reasoning" if field == "reasoning_content" else "text"
        if self.open is None or self.open.kind != kind:
            self._start(Block(kind, []))
            if kind == "text" and self.text_break:
                text = text.removeprefix(self.text_break)
        if text:
            self._append(text)

    def tool(self, delta):
        """A call's delta: its header or a part of its arguments."""
        function = delta["function"]
        if "name" in function:
            self._start(Block("tool", [], call_id=delta["id"], name=function["name"]))
        if arguments := function.get("arguments"):
            self._append(arguments)

    def finish(self, incomplete, reasoning_open):
        """Close the open block, and add an empty text block if there is no text and no call."""
        if self.open is not None:
            cut = incomplete and (self.open.kind != "reasoning" or reasoning_open)
            self._close("incomplete" if cut else "completed")
        if all(block.kind == "reasoning" for block in self.blocks):
            self._start(Block("text", []))
            self._close("incomplete" if incomplete else "completed")
        return self.blocks


def _validate(validator, value):
    try:
        validator.validate(value)
    except AttributeError as error:
        # Where only a $ref leads, no meta-schema has checked an $id to be a string.
        raise SchemaEvaluationError(
            "schema reference could not be evaluated"
        ) from error


def validate_response_content(content, validator):
    if validator is None:
        return
    try:
        value = json_codec.loads(content)
        _validate(validator, value)
    except SchemaEvaluationError as error:
        raise APIError(500, str(error), "output_validation_failed") from error
    except (ValueError, ValidationError, Unresolvable, RecursionError) as error:
        raise APIError(
            500,
            f"model returned invalid structured output: {error}",
            "invalid_model_output",
        ) from error
