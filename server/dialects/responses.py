"""OpenAI's Responses API: routes, stored responses, conversion to Chat, answers."""

import re
import threading
from dataclasses import dataclass
from functools import partial

from .. import json_codec, request_fields
from .. import protocol as wire
from ..chat_messages import field_value, media_content, media_part, media_urls
from ..errors import APIError, oldest_image_named
from ..lru import LRUCache
from ..metrics import timings_dict
from ..output import Block, BlockSequencer
from ..tool_schema import TAG_NAME_RULE, ResponsesTool, is_tag_name, redeclared

RESPONSE_PATH = re.compile(r"/v1/responses/(resp_[A-Za-z0-9_]+)")

# Opens the encrypted_content of Splash's compaction items: a summary, as plain text.
SUMMARY_MARK = "splash-summary:"
SUMMARY_REQUEST = (
    "The conversation has grown too long and will be cut here. Do not go on with the "
    "work and call no tool: answer with a summary for whoever takes the work over, who "
    "will see your summary and some of the user's messages, but none of your messages "
    "and no tool output. Write down, exactly and without repeating yourself:\n"
    "- what the user wants, with every instruction, limit and preference they gave;\n"
    "- what is done: files read or changed, commands run and what came of them;\n"
    "- what was found out or decided, and why, with the paths, names, values and error "
    "messages the work still needs;\n"
    "- what is unfinished, what is known to fail, and the next step to take."
)
SUMMARY_LEAD = (
    "The conversation was cut here. This summary of it, written before the cut, "
    "replaces the messages and tool output you no longer see; go on from where it "
    "leaves the work:\n\n"
)


def post(exchange, body, deadline):
    streamed, flags = request_fields.generation(body)
    job, conversation = prepare(
        exchange.app,
        body,
        deadline=deadline,
        flags=flags,
        reserve_input=exchange.reserve_input,
    )
    respond = stream if streamed else complete
    return job, partial(respond, exchange, conversation=conversation)


def get(exchange, response_id):
    stored = exchange.app.response_store.get(response_id)
    if stored is None:
        exchange.safe_error(APIError(404, "response not found", "not_found_error"))
    else:
        exchange.send_json(200, stored.response)


def delete(exchange, response_id):
    if not exchange.app.response_store.delete(response_id):
        exchange.safe_error(APIError(404, "response not found", "not_found_error"))
        return
    exchange.send_json(
        200,
        {"id": response_id, "object": "response", "deleted": True},
    )


@dataclass(slots=True)
class Conversation:
    """What an answer needs of its conversation; `items` is None when not stored. An
    answer that `compacts` is a summary, which replaces all but its rules and tools."""

    previous_id: str | None
    store: bool
    items: list | None
    compacts: bool = False
    previous_history_json: bytes | None = None
    added_items: list | None = None


def prepare(app, body, *, deadline, reserve_input, flags=wire.RequestFlag(0)):
    """The generation job of a Responses request and its Conversation;
    `reserve_input(size)` reserves body budget for the response it continues."""
    store = body.get("store")
    if store is not None and not isinstance(store, bool):
        raise APIError(400, "store must be a boolean")
    store = True if store is None else store
    previous_id = body.get("previous_response_id")
    if previous_id is not None and (
        not isinstance(previous_id, str) or not previous_id
    ):
        raise APIError(400, "previous_response_id must be a non-empty string")
    with app.preparation(deadline) as without_slot:
        previous_items = []
        previous_history_json = None
        if previous_id is not None:
            previous = app.response_store.get(previous_id)
            if previous is None:
                # Clients key on this code to resend the full history.
                raise APIError(
                    404,
                    "previous response not found",
                    "previous_response_not_found",
                )
            # Reserved before the history is materialized.
            reserve_input(len(previous.history_json))
            previous_history_json = previous.history_json
            previous_items = json_codec.loads(previous_history_json)
        added_items = canonical_input(body.get("input"))
        items = [*previous_items, *added_items]
        chat, named = to_chat_body(body, items)
        with oldest_image_named(_image_paths(body.get("input"))):
            job = app.chat_job(
                chat,
                deadline=deadline,
                without_slot=without_slot,
                flags=flags,
                output_field="max_output_tokens",
                responses_tools=named,
            )
        compacts = _compacts(items)
        splice = store and not compacts and previous_history_json is not None
        conversation = Conversation(
            previous_id,
            store,
            items if store else None,
            compacts,
            previous_history_json if splice else None,
            list(added_items) if splice else None,
        )
        # Charged to the request body budget until the job is released.
        job.retained_input = conversation.items
        if store and job.pixel_provider is not None:
            # A PDF is still a file here: only the provider holds its page URLs.
            job.retained_image_bytes = sum(
                map(len, media_urls(chat["messages"], "image_url"))
            )
        return job, conversation


def persist(app, conversation, response, output):
    if not conversation.store:
        return
    prefix = conversation.previous_history_json
    if (
        not conversation.compacts
        and conversation.added_items is not None
        and isinstance(prefix, bytes)
        and prefix.startswith(b"[")
        and prefix.endswith(b"]")
        and (
            prefix == b"[]"
            or (prefix[1] not in b" \t\r\n" and prefix[-2] not in b" \t\r\n")
        )
    ):
        # Append only this turn's input and output to the previously encoded history.
        suffix = json_codec.encode([*conversation.added_items, *output])
        if prefix == b"[]":
            history_json = suffix
        elif suffix == b"[]":
            history_json = prefix
        else:
            history_json = prefix[:-1] + b"," + suffix[1:]
        stored = app.response_store.put(response, history_json=history_json)
    else:
        items = conversation.items
        if conversation.compacts:
            # Without a summary, the trigger alone goes.
            items = _rules(items) if output else items[:-1]
        stored = app.response_store.put(response, [*items, *output])
    if not stored:
        response["store"] = False
        conversation.store = False


@dataclass(frozen=True, slots=True)
class StoredResponse:
    response_json: bytes
    history_json: bytes

    @property
    def size(self):
        return len(self.response_json) + len(self.history_json)

    @property
    def response(self):
        return json_codec.loads(self.response_json)


class ResponseStore:
    """Process-local Responses state with one strict byte-budgeted LRU."""

    BUDGET_BYTES = 64 * 1024 * 1024

    def __init__(self):
        self.records = LRUCache(self.BUDGET_BYTES)
        self.hits = 0
        self.misses = 0
        self.lock = threading.Lock()

    def get(self, response_id):
        with self.lock:
            record = self.records.get(response_id)
            if record is None:
                self.misses += 1
            else:
                self.hits += 1
        return record

    def put(self, response, history_items=None, *, history_json=None):
        if (history_items is None) == (history_json is None):
            raise TypeError("specify exactly one of history_items or history_json")
        if history_json is not None:
            if not isinstance(history_json, bytes):
                raise TypeError("history_json must be bytes")
            encoded_history = history_json
        else:
            encoded_history = json_codec.encode(history_items)
        record = StoredResponse(json_codec.encode(response), encoded_history)
        with self.lock:
            return self.records.put(response["id"], record, record.size)

    def delete(self, response_id):
        with self.lock:
            return self.records.pop(response_id) is not None

    def stats(self):
        with self.lock:
            return {
                "entries": len(self.records),
                "bytes": self.records.bytes,
                "budget_bytes": self.records.budget_bytes,
                "evictions": self.records.evictions,
                "hits": self.hits,
                "misses": self.misses,
            }


def _text_parts(value, kinds=("input_text", "output_text", "text")):
    """Text content as canonical text parts: a string as one."""
    if value is None:
        return []
    if isinstance(value, str):
        return [{"type": "text", "text": value}]
    if not isinstance(value, list):
        raise APIError(400, "Responses content must be text")
    if any(
        not isinstance(part, dict)
        or part.get("type") not in kinds
        or not isinstance(part.get("text"), str)
        for part in value
    ):
        raise APIError(400, "only text Responses content is supported")
    return [{"type": "text", "text": part["text"]} for part in value]


def _text(value, kinds=("input_text", "output_text", "text")):
    return media_content(_text_parts(value, kinds), apart=False)


def _content(content):
    """User and tool-result content share the same text/image conversion."""
    if not isinstance(content, list):
        return _text(content)
    parts = []
    for part in content:
        if not isinstance(part, dict):
            raise APIError(400, "Responses content parts must be objects")
        kind = part.get("type")
        if kind == "input_image":
            image_url = part.get("image_url")
            url = image_url.get("url") if isinstance(image_url, dict) else image_url
            parts.append(media_part(url, "image_url"))
        elif kind == "input_file":
            parts.append(
                {"type": "file", "file": {k: v for k, v in part.items() if k != "type"}}
            )
        elif kind in ("input_text", "output_text", "text") and isinstance(
            part.get("text"), str
        ):
            parts.append({"type": "text", "text": part["text"]})
        else:
            raise APIError(
                400, "only text, image and inline PDF Responses content is supported"
            )
    return media_content(parts, apart=True)


def _compacts(items):
    return items[-1].get("type") == "compaction_trigger"


def _rules(items):
    """The items that a summary does not replace."""
    return [
        item
        for item in items
        if item.get("type") == "additional_tools"
        or item.get("role") in ("system", "developer")
    ]


def _summary(item):
    content = item.get("encrypted_content")
    if not isinstance(content, str) or not content.startswith(SUMMARY_MARK):
        raise APIError(
            400,
            "Splash reads only the compaction items it wrote; start a new session, or "
            "continue this one with the provider that compacted it",
        )
    return content.removeprefix(SUMMARY_MARK)


def normalize_input(instructions, items):
    """The Chat messages of a Responses input, and the tools its additional_tools items
    declare, by name (to_chat_tools)."""
    named = {}
    instructions = "" if instructions is None else instructions
    if not isinstance(instructions, str):
        raise APIError(400, "instructions must be a string")
    if not isinstance(items, list) or not items:
        raise APIError(400, "input must be a non-empty string or array")
    messages, pending = [], None
    if instructions:
        messages.append({"role": "system", "content": instructions})

    def assistant():
        """The assistant message consecutive items make, its texts lists until flush."""
        nonlocal pending
        pending = pending or {"role": "assistant", "content": []}
        return pending

    def flush():
        nonlocal pending
        if pending is not None:
            pending["content"] = media_content(pending["content"], apart=True)
            if "reasoning_content" in pending:
                pending["reasoning_content"] = "".join(pending["reasoning_content"])
            messages.append(pending)
            pending = None

    def add_call(call_id, name, arguments):
        function = {"name": name, "arguments": arguments}
        assistant().setdefault("tool_calls", []).append(
            {"id": call_id, "type": "function", "function": function}
        )

    for item in items:
        if not isinstance(item, dict):
            raise APIError(400, "each input item must be an object")
        kind = field_value(item, "type", "message")
        if kind == "message":
            role = item.get("role")
            if role == "user":
                flush()
                messages.append(
                    {"role": role, "content": _content(item.get("content"))}
                )
                continue
            parts = _text_parts(item.get("content"))
            if role in ("system", "developer"):
                flush()
                messages.append(
                    {"role": "system", "content": media_content(parts, apart=True)}
                )
            elif role == "assistant":
                assistant()["content"] += (part for part in parts if part["text"])
            else:
                raise APIError(400, f"unsupported message role: {role}")
        elif kind == "reasoning":
            content = item.get("content")
            text = (
                _text(content, ("reasoning_text", "text"))
                if content is not None
                else ""
            )
            text = text or _text(item.get("summary", []), ("summary_text",))
            if text:
                assistant().setdefault("reasoning_content", []).append(text)
        elif kind in ("function_call", "custom_tool_call"):
            custom = kind == "custom_tool_call"
            field = "input" if custom else "arguments"
            call_id, name, arguments = map(item.get, ("call_id", "name", field))
            if not all(isinstance(value, str) and value for value in (call_id, name)):
                raise APIError(400, f"{kind} requires call_id and name")
            if not isinstance(arguments, str):
                text = "a string" if custom else "JSON text"
                raise APIError(400, f"{kind} {field} must be {text}")
            namespace = item.get("namespace")
            if namespace is not None:
                name = _namespace_alias(namespace, name)
            # A custom tool's call as the function the model made it (_custom_function).
            add_call(call_id, name, {CUSTOM_INPUT: arguments} if custom else arguments)
        elif kind == "tool_search_call":
            call_id, arguments = item.get("call_id"), item.get("arguments")
            if not (isinstance(call_id, str) and isinstance(arguments, (dict, str))):
                raise APIError(400, "tool_search_call requires call_id and arguments")
            add_call(call_id, TOOL_SEARCH, arguments)
        elif kind in ("function_call_output", "custom_tool_call_output"):
            call_id, output = item.get("call_id"), item.get("output")
            if not isinstance(call_id, str) or not call_id:
                raise APIError(400, f"{kind} requires call_id")
            if isinstance(output, dict):
                # One without content is itself the result, not written as text.
                output = (
                    output["content"]
                    if "content" in output
                    else json_codec.dumps(output)
                )
            flush()
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _content(output),
                }
            )
        elif kind in ("additional_tools", "tool_search_output"):
            tools, listed = to_chat_tools(item.get("tools"))
            if kind == "tool_search_output":
                call_id = item.get("call_id")
                if not isinstance(call_id, str):
                    raise APIError(400, "tool_search_output requires call_id")
                flush()
                found = "Tools found: " + (", ".join(listed) or "none")
                messages.append(
                    {"role": "tool", "tool_call_id": call_id, "content": found}
                )
            if tools:
                named = _merged_names(named, listed)
                flush()
                messages.append({"role": "system", "tools": tools})
        elif kind == "compaction":
            flush()
            messages.append({"role": "user", "content": SUMMARY_LEAD + _summary(item)})
        elif kind == "compaction_trigger":
            if item is not items[-1]:
                raise APIError(400, "compaction_trigger must be the last input item")
            flush()
            messages.append({"role": "user", "content": SUMMARY_REQUEST})
        else:
            raise APIError(
                400,
                "only message, reasoning, function_call, function_call_output, "
                "custom_tool_call, custom_tool_call_output, tool_search_call, "
                "tool_search_output, additional_tools, compaction and "
                "compaction_trigger input items are supported",
            )
    flush()
    return messages, named


def _image_paths(items):
    """Only the current input has client-editable paths, not stored history."""
    for i, item in enumerate(items if isinstance(items, list) else ()):
        kind = field_value(item, "type", "message")
        if kind == "message" and item.get("role") == "user":
            field, parts = "content", item.get("content")
        elif kind in ("function_call_output", "custom_tool_call_output"):
            field, parts = "output", item.get("output")
            if isinstance(parts, dict):
                field, parts = "output.content", parts.get("content")
        else:
            continue
        if isinstance(parts, list):
            for j, part in enumerate(parts):
                if part.get("type") == "input_image":
                    yield f"input[{i}].{field}[{j}].input_image"


def canonical_input(items):
    """A Responses input as its list of items."""
    if isinstance(items, str):
        return [{"type": "message", "role": "user", "content": items}]
    if not isinstance(items, list):
        raise APIError(400, "input must be a non-empty string or array")
    return items


# The string parameter of the function that stands for a custom tool.
CUSTOM_INPUT = "input"
TOOL_SEARCH = "tool_search"

# Tools OpenAI's servers run, dated versions too (web_search_preview_2025_03_11).
HOSTED_TOOL = re.compile(
    r"(web_search(_preview)?|file_search|code_interpreter|image_generation|mcp"
    r"|tool_search)"
    r"(_\d{4}_\d{2}_\d{2})?"
)


def _namespace_alias(namespace, name):
    """The name a namespace's tool goes by in the prompt and its calls."""
    if not (
        isinstance(namespace, str) and namespace and isinstance(name, str) and name
    ):
        raise APIError(400, "invalid namespace tool name")
    return f"{namespace}__{name}"


def _response_function(tool):
    function = {
        key: tool[key]
        for key in ("name", "description", "parameters", "strict")
        if key in tool
    }
    return {"type": "function", "function": function}


def _custom_function(tool):
    """A custom tool as the function the model calls, of one string: its input."""
    name = tool.get("name")
    if not is_tag_name(name):
        raise APIError(400, f"custom tool name must be {TAG_NAME_RULE}")
    description = field_value(tool, "description", "")
    if not isinstance(description, str):
        raise APIError(400, f"custom tool {name} description must be a string")
    form = tool.get("format")
    if form is None:
        form = {"type": "text"}
    if not isinstance(form, dict) or form.get("type") not in ("text", "grammar"):
        raise APIError(400, f"custom tool {name} format must be text or a grammar")
    explained = "The tool's input, as raw text."
    if form["type"] == "grammar":
        syntax, definition = form.get("syntax"), form.get("definition")
        if not isinstance(syntax, str) or not isinstance(definition, str):
            raise APIError(
                400, f"custom tool {name} grammar needs syntax and definition"
            )
        explained = (
            "The tool's input, as raw text that this "
            f"{syntax} grammar accepts:\n{definition}"
        )
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    CUSTOM_INPUT: {"type": "string", "description": explained}
                },
                "required": [CUSTOM_INPUT],
                "additionalProperties": False,
            },
        },
    }


def to_chat_tools(tools):
    """The Chat function tools of `tools`, and each ResponsesTool by the name the model
    sees."""
    if not isinstance(tools, list):
        raise APIError(400, "tools must be an array")
    output, named = [], {}

    def offer(tool, namespace=None):
        kind = tool.get("type") if isinstance(tool, dict) else type(tool).__name__
        searches = kind == TOOL_SEARCH and tool.get("execution") == "client"
        if kind not in ("function", "custom") and not searches:
            refusal = (
                "only function, custom and client-run tool_search tools are "
                f"supported, not {kind!r}"
            )
            if isinstance(kind, str) and HOSTED_TOOL.fullmatch(kind):
                refusal += (
                    f": OpenAI's servers run {kind!r} tools, and Splash runs no "
                    "tool itself; offer it as a function tool your client "
                    "runs, or leave it out"
                )
            raise APIError(400, refusal)
        if searches:
            tool = {**tool, "name": TOOL_SEARCH}
        name = tool.get("name")
        alias = name if namespace is None else _namespace_alias(namespace, name)
        custom = kind == "custom"
        function = _custom_function(tool) if custom else _response_function(tool)
        # `named` is keyed by the name, which normalize_tools checks only later.
        if not is_tag_name(alias):
            raise APIError(400, f"tool name must be {TAG_NAME_RULE}")
        if namespace is not None:
            function["function"]["name"] = alias
        named[alias] = ResponsesTool(namespace, name, kind)
        output.append(function)

    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            namespace, children = tool.get("name"), tool.get("tools")
            if not isinstance(children, list):
                raise APIError(400, "namespace tools must be an array")
            for child in children:
                offer(child, namespace)
        else:
            offer(tool)
    return output or None, named


def _merged_names(names, later):
    """`names` and `later`, whose tools replace those of the same namespace and name."""
    for alias, tool in later.items():
        known = names.get(alias, tool)
        # Namespace a's `b__c` and namespace a__b's `c` are both `a__b__c`.
        if (known.namespace, known.name) != (tool.namespace, tool.name):
            raise APIError(400, f"duplicate tool name: {alias}")
    return redeclared((names, later))


def _response_format(text):
    if text is None:
        return None
    if not isinstance(text, dict) or not isinstance(
        text.get("format"), (dict, type(None))
    ):
        raise APIError(400, "text.format must be an object")
    value = text.get("format")
    if value is None or value.get("type") == "text":
        return None
    if value.get("type") == "json_object":
        return {"type": "json_object"}
    if value.get("type") != "json_schema":
        raise APIError(400, "only text and JSON text formats are supported")
    return {
        "type": "json_schema",
        "json_schema": {
            key: value[key]
            for key in ("name", "description", "schema", "strict")
            if key in value
        },
    }


def to_chat_body(body, items):
    """A Responses request as a Chat body, and its tools by name (to_chat_tools)."""
    if body.get("conversation") is not None:
        raise APIError(400, "conversation is not supported")
    if body.get("background") not in (None, False):
        raise APIError(400, "background responses are not supported")
    if body.get("truncation") not in (None, "disabled"):
        raise APIError(400, "only disabled truncation is supported")
    messages, named = normalize_input(body.get("instructions"), items)
    chat = {
        "messages": messages,
        "parallel_tool_calls": body.get("parallel_tool_calls"),
    }
    if body.get("tools") is not None:
        chat["tools"], top = to_chat_tools(body["tools"])
        # The input declares its tools after these.
        named = _merged_names(top, named)
    if _compacts(items):
        body = {**body, "tool_choice": "none", "text": None, "stop": None}
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        if choice.get("type") not in ("function", "custom") or not isinstance(
            choice.get("name"), str
        ):
            raise APIError(400, "invalid named tool_choice")
        name = choice["name"]
        namespace = choice.get("namespace")
        if namespace is not None:
            name = _namespace_alias(namespace, name)
        if named.get(name) != ResponsesTool(namespace, choice["name"], choice["type"]):
            raise APIError(400, "invalid named tool_choice")
        choice = {"type": "function", "function": {"name": name}}
    if choice is not None:
        chat["tool_choice"] = choice
    reasoning = body.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise APIError(400, "reasoning must be an object")
    if reasoning and reasoning.get("effort") is not None:
        chat["reasoning_effort"] = reasoning["effort"]
    response_format = _response_format(body.get("text"))
    if response_format is not None:
        chat["response_format"] = response_format
    aliases = {"max_output_tokens": "max_completion_tokens"}
    # Chat refuses a field Splash cannot honor, such as logit_bias.
    for field_name in (
        "model",
        *request_fields.CHAT_GENERATION_FIELDS,
        "stop",
        "max_output_tokens",
        "chat_template_kwargs",
        "preserve_thinking",
        "thinking_token_budget",
    ):
        if field_name in body and body[field_name] is not None:
            chat[aliases.get(field_name, field_name)] = body[field_name]
    return chat, named


def complete(exchange, job, *, conversation):
    app = exchange.app
    sequencer = BlockSequencer(chat_format=job.chat_format)
    collected = exchange.collect(
        job,
        on_text=sequencer.text,
        on_tool_delta=sequencer.tool,
    )
    result = collected.result
    incomplete = result.reason == "length"
    blocks = sequencer.finish(collected.cut, collected.reasoning_open)
    if conversation.compacts:
        blocks = [] if incomplete else [_summary_block(blocks)]
    output = output_items(job, blocks)
    response = response_object(
        app.response_model,
        job,
        conversation,
        "incomplete" if incomplete else "completed",
        output,
        result=result,
        called=collected.called,
    )
    persist(app, conversation, response, output)
    exchange.send_json(200, response)


def stream(exchange, job, *, conversation):
    app = exchange.app

    def snapshot(status, items, **fields):
        return response_object(
            app.response_model, job, conversation, status, items, **fields
        )

    output, sequence = [], 0

    def send(event, **payload):
        nonlocal sequence
        exchange.event_sse(
            event, {"type": event, "sequence_number": sequence, **payload}
        )
        sequence += 1

    def begin():
        if exchange.response_started:
            return
        exchange.start_event_stream()
        send("response.created", response=snapshot("in_progress", []))
        send("response.in_progress", response=snapshot("in_progress", []))

    def open_item(index, block):
        item = output_item(job, block, index)
        send("response.output_item.added", output_index=index, item=item)
        if block.kind == "reasoning":
            send(
                "response.reasoning_summary_part.added",
                item_id=item["id"],
                output_index=index,
                summary_index=0,
                part={"type": "summary_text", "text": ""},
            )
        elif block.kind == "text":
            send(
                "response.content_part.added",
                item_id=item["id"],
                output_index=index,
                content_index=0,
                part={"type": "output_text", "text": "", "annotations": []},
            )

    def item_delta(index, block, text):
        if block.kind == "tool":
            if called_tool(job, block).kind != "function":
                # The input, read out of the arguments, is sent when the call closes.
                return
            event, extra = "response.function_call_arguments.delta", {}
        elif block.kind == "reasoning":
            event, extra = (
                "response.reasoning_summary_text.delta",
                {"summary_index": 0},
            )
        else:
            event, extra = (
                "response.output_text.delta",
                {"content_index": 0, "logprobs": []},
            )
        send(
            event,
            item_id=output_item_id(job, block.kind, index),
            output_index=index,
            delta=text,
            **extra,
        )

    def close_item(index, block):
        item = output_item(job, block, index)
        if item["type"] == "custom_tool_call":
            for event, field in (("delta", "delta"), ("done", "input")):
                send(
                    f"response.custom_tool_call_input.{event}",
                    item_id=item["id"],
                    output_index=index,
                    **{field: item["input"]},
                )
        elif item["type"] == "function_call":
            send(
                "response.function_call_arguments.done",
                item_id=item["id"],
                output_index=index,
                name=item["name"],
                arguments=item["arguments"],
            )
        elif block.kind == "reasoning":
            part = {"type": "summary_text", "text": block.text}
            send(
                "response.reasoning_summary_text.done",
                item_id=item["id"],
                output_index=index,
                summary_index=0,
                text=block.text,
            )
            payload = {
                "item_id": item["id"],
                "output_index": index,
                "summary_index": 0,
                "part": part,
            }
            if block.status == "incomplete":
                payload["status"] = "incomplete"
            send("response.reasoning_summary_part.done", **payload)
        elif block.kind == "text":
            part = item["content"][0]
            send(
                "response.output_text.done",
                item_id=item["id"],
                output_index=index,
                content_index=0,
                text=part["text"],
                logprobs=[],
            )
            send(
                "response.content_part.done",
                item_id=item["id"],
                output_index=index,
                content_index=0,
                part=part,
            )
        send("response.output_item.done", output_index=index, item=item)
        output.append(item)

    compacts = conversation.compacts
    callbacks = () if compacts else (open_item, item_delta, close_item)
    sequencer = BlockSequencer(*callbacks, chat_format=job.chat_format)

    def keepalive():
        begin()
        if compacts or not sequencer.blocks:
            send("response.in_progress", response=snapshot("in_progress", []))
        else:
            # response.in_progress carries a snapshot, which would replace the output
            # streamed so far.
            exchange.sse_keepalive()

    def run():
        collected = exchange.collect(
            job,
            on_start=begin,
            streaming=True,
            on_text=sequencer.text,
            on_tool_delta=sequencer.tool,
            on_idle=keepalive,
            on_progress=lambda progress: send(
                "response.in_progress",
                response=snapshot("in_progress", []),
                prompt_progress=progress,
            ),
        )
        result = collected.result
        incomplete = result.reason == "length"
        blocks = sequencer.finish(collected.cut, collected.reasoning_open)
        if compacts and not incomplete:
            summary = _summary_block(blocks)
            open_item(0, summary)
            close_item(0, summary)
        status = "incomplete" if incomplete else "completed"
        response = snapshot(status, output, result=result, called=collected.called)
        persist(app, conversation, response, output)
        send(f"response.{status}", response=response)

    def send_error(error):
        send(
            "response.failed",
            response=snapshot(
                "failed", output, error=exchange.errors.payload(error)["error"]
            ),
        )

    exchange.guarded_stream(job, run, send_error)


def response_object(
    model, job, conversation, status, output, result=None, error=None, called=False
):
    usage = None
    if result is not None:
        cache = result.cache
        usage = {
            "input_tokens": result.prompt_tokens,
            "input_tokens_details": {
                "cached_tokens": cache.matched_tokens,
                # Prefix cache writes cost nothing, so none is priced apart.
                "cache_write_tokens": 0,
                **cache.reuse(),
            },
            "output_tokens": result.completion_tokens,
            "output_tokens_details": {"reasoning_tokens": job.reasoning_tokens},
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        }
    text_format = job.response_format or {"type": "text"}
    if text_format.get("type") == "json_schema":
        text_format = {"type": "json_schema", **text_format["json_schema"]}
    return {
        "id": f"resp_{job.public_id}",
        "object": "response",
        "created_at": job.created_at,
        "status": status,
        "incomplete_details": (
            {"reason": "max_output_tokens"} if status == "incomplete" else None
        ),
        "error": error,
        "model": model,
        "output": output,
        "parallel_tool_calls": (
            job.tool_policy.parallel if job.tool_policy is not None else True
        ),
        "store": conversation.store,
        "previous_response_id": conversation.previous_id,
        "text": {"format": text_format},
        "usage": usage,
        **({} if result is None else {"timings": timings_dict(result)}),
        "end_turn": result is not None and result.reason == "stop" and not called,
    }


_ITEM_PREFIXES = {
    "reasoning": "rs",
    "text": "msg",
    "tool": "fc",
    "custom": "ctc",
    TOOL_SEARCH: "tsc",
    "compaction": "cmp",
}


def _summary_block(blocks):
    """The one block a compaction returns of an output: its texts, a blank line apart."""
    texts = (block.text for block in blocks if block.kind == "text")
    text = "\n\n".join(texts).strip()
    if not text:
        raise APIError(500, "the model wrote no summary", "invalid_model_output")
    return Block("compaction", [SUMMARY_MARK + text], status="completed")


def output_item_id(job, kind, index):
    return f"{_ITEM_PREFIXES[kind]}_{job.public_id}_{index}"


def called_tool(job, block):
    """The tool that `block` calls, as the request named it, or None."""
    if block.kind != "tool":
        return None
    tools = job.tool_policy.responses_tools if job.tool_policy else {}
    return tools.get(block.name, ResponsesTool(None, block.name, "function"))


def custom_input(arguments):
    """A custom tool's input string, or the arguments as written when they hold none."""
    try:
        value = json_codec.loads(arguments)
    except ValueError:
        return arguments
    if isinstance(value, dict) and isinstance(value.get(CUSTOM_INPUT), str):
        return value[CUSTOM_INPUT]
    return arguments


def output_item(job, block, index):
    """The output item of `block`; one in progress carries no text or arguments yet."""
    status = block.status
    text = "" if status == "in_progress" else block.text
    tool = called_tool(job, block)
    kind = block.kind if tool is None or tool.kind == "function" else tool.kind
    item_id = output_item_id(job, kind, index)
    if kind == TOOL_SEARCH:
        try:
            arguments = json_codec.loads(text or "{}")
        except ValueError:
            arguments = text
        return {
            "id": item_id,
            "type": "tool_search_call",
            "status": status,
            "call_id": block.call_id,
            "execution": "client",
            "arguments": arguments,
        }
    if tool is not None:
        custom = kind == "custom"
        item = {
            "id": item_id,
            "type": "custom_tool_call" if custom else "function_call",
            "status": status,
            "call_id": block.call_id,
            "name": tool.name,
        }
        if custom:
            item["input"] = custom_input(text)
        else:
            item["arguments"] = text
        if tool.namespace is not None:
            item["namespace"] = tool.namespace
        return item
    if block.kind == "reasoning":
        return {
            "id": item_id,
            "type": "reasoning",
            "status": status,
            "summary": ([{"type": "summary_text", "text": text}] if text else []),
            "content": ([{"type": "reasoning_text", "text": text}] if text else []),
            "encrypted_content": None,
        }
    if block.kind == "compaction":
        return {"id": item_id, "type": "compaction", "encrypted_content": text}
    return {
        "id": item_id,
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": (
            []
            if status == "in_progress"
            else [{"type": "output_text", "text": text, "annotations": []}]
        ),
    }


def output_items(job, blocks):
    return [output_item(job, block, index) for index, block in enumerate(blocks)]
