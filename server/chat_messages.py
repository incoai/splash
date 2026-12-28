"""Chat message normalization, which every API's request reaches."""

from __future__ import annotations

import json
import math
from itertools import groupby

from . import json_codec
from .documents import checked_file
from .errors import APIError

VISION_UNAVAILABLE = "this model is serving without vision"


def field_value(value, key, default):
    """A null field counts as one left out."""
    field = value.get(key)
    return default if field is None else field


# An assistant's refusal is text in a field of its own.
TEXT_PARTS = ("text", "input_text", "output_text", "refusal")


def _part_text(part):
    text = field_value(part, "refusal" if part["type"] == "refusal" else "text", "")
    if not isinstance(text, str):
        raise APIError(400, "text message content must be a string")
    return text


def _text_content(content, apart=False):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind not in TEXT_PARTS:
                raise APIError(400, "only text message content is supported")
            parts.append({"type": "text", "text": _part_text(part)})
        return media_content(parts, apart=apart)
    raise APIError(400, "message content must be text")


VALID_IMAGE_DETAILS = ("auto", "low", "high")


def media_urls(messages, kind):
    """The data URLs of the `kind` parts (image_url or video_url), in render order."""
    return [
        part[kind]["url"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == kind
    ]


def media_details(messages, kind):
    """Detail hints ('auto', 'low', or 'high') of the `kind` parts, aligned with media_urls."""
    return [
        part[kind].get("detail", "auto")
        if part[kind].get("detail") in VALID_IMAGE_DETAILS
        else "auto"
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == kind
    ]


def media_part(url, kind, detail=None):
    if not isinstance(url, str):
        raise APIError(400, f"invalid {kind.removesuffix('_url')} content part")
    payload = {"url": url}
    if detail in VALID_IMAGE_DETAILS and detail != "auto":
        payload["detail"] = detail
    return {"type": kind, kind: payload}


def media_content(parts, *, apart):
    """The parts, or their joined text unless one is media or `apart` keeps several."""
    if (apart and len(parts) > 1) or any(part["type"] != "text" for part in parts):
        return parts
    return "".join(part["text"] for part in parts)


def _require_vision(modality, vision):
    """Reject image, PDF or video input before it is decoded or rendered."""
    if not vision:
        raise APIError(400, f"{modality} input is not supported: {VISION_UNAVAILABLE}")


def _user_content(content, vision, apart, video):
    """Every API's media is accepted or rejected here, before it is decoded."""
    if not isinstance(content, list):
        return _text_content(content)
    parts = []
    for part in content:
        if not isinstance(part, dict):
            raise APIError(400, "message content parts must be objects")
        kind = part.get("type")
        if kind in ("image_url", "input_image"):
            _require_vision("image", vision)
            image_url = part.get("image_url")
            url = image_url.get("url") if isinstance(image_url, dict) else image_url
            detail = (
                image_url.get("detail")
                if isinstance(image_url, dict)
                else part.get("detail")
            )
            parts.append(media_part(url, "image_url", detail))
        elif kind in TEXT_PARTS:
            parts.append({"type": "text", "text": _part_text(part)})
        elif kind == "file":
            _require_vision("PDF", vision)
            data = checked_file(part.get("file"))
            parts.append({"type": "file", "file": {"file_data": data}})
        elif kind in ("video_url", "input_video", "video") and video:
            # Chat's part, and the template's other names for it.
            _require_vision("video", vision)
            value = part.get("video" if kind == "video" else "video_url")
            url = value.get("url") if isinstance(value, dict) else value
            parts.append(media_part(url, "video_url"))
        elif kind in ("video", "video_url", "input_audio"):
            raise APIError(400, f"{kind} content is not supported")
        else:
            raise APIError(400, "unsupported message content part")
    return media_content(parts, apart=apart)


def _call_arguments(arguments):
    """An object, or the text of a call that was cut or is malformed."""
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        try:
            # Some providers send a call without arguments as "".
            parsed = json_codec.loads(arguments.strip() or "{}")
        except ValueError:
            return arguments
        return parsed if isinstance(parsed, dict) else arguments
    return arguments if isinstance(arguments, dict) else json_codec.dumps(arguments)


def _merged(contents, apart):
    """The leading system messages' contents as one, a blank line apart."""
    pieces = [[]]
    for content in contents:
        texts = (
            [content]
            if isinstance(content, str)
            else [part["text"] for part in content]
        )
        if any(texts):
            if pieces[-1]:
                pieces[-1].append("\n\n")
            pieces[-1].append(texts[0])
            pieces += ([text] for text in texts[1:])
    return media_content(
        [{"type": "text", "text": "".join(piece)} for piece in pieces], apart=apart
    )


def normalize_messages(messages, *, vision, frames_text_parts=False, video=False):
    """`messages` checked and canonical, a system message's tools before its text."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "messages must be a non-empty array")
    normalized = []
    has_user = False
    # The function that each call so far names, by the call's id.
    called = {}
    # Until another role comes, `leading` is the system message that merges `contents`.
    begun = False
    leading, contents = None, []
    for message in messages:
        if not isinstance(message, dict):
            raise APIError(400, "each message must be an object")
        role = message.get("role")
        if role in ("system", "developer"):
            text = _text_content(message.get("content"), frames_text_parts)
            tools = field_value(message, "tools", [])
            if not isinstance(tools, list):
                raise APIError(400, "system message tools must be an array")
            if tools:
                normalized.append({"role": "system", "tools": tools})
            if leading is not None:
                contents.append(text)
            elif text or not tools:
                normalized.append({"role": "system", "content": text})
                if not begun:
                    leading, contents = normalized[-1], [text]
            continue
        if role not in ("user", "assistant", "tool"):
            raise APIError(400, f"unsupported message role: {role}")
        if leading is not None:
            leading["content"] = _merged(contents, frames_text_parts)
        begun, leading = True, None
        has_user |= role == "user"
        content = message.get("content")
        item = {
            "role": role,
            "content": _user_content(content, vision, frames_text_parts, video)
            if role in ("user", "tool")
            else _text_content(content, frames_text_parts),
        }
        if role == "assistant":
            reasoning = message.get("reasoning_content")
            if reasoning is None and isinstance(message.get("reasoning"), str):
                reasoning = message["reasoning"]
            if reasoning is not None:
                item["reasoning_content"] = _text_content(reasoning)
        if role == "assistant" and message.get("tool_calls") is not None:
            if not isinstance(message["tool_calls"], list):
                raise APIError(400, "assistant tool_calls must be an array")
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict) or not isinstance(
                    function.get("name"), str
                ):
                    raise APIError(400, "invalid assistant tool call")
                calls.append(
                    {
                        "type": "function",
                        "function": {
                            "name": function["name"],
                            "arguments": _call_arguments(function.get("arguments")),
                        },
                    }
                )
                if call.get("id") is not None:
                    if not isinstance(call["id"], str):
                        raise APIError(400, "tool call id must be a string")
                    calls[-1]["id"] = call["id"]
                    called[call["id"]] = function["name"]
            item["tool_calls"] = calls
        if role == "tool" and message.get("tool_call_id") is not None:
            tool_call_id = message["tool_call_id"]
            if not isinstance(tool_call_id, str):
                raise APIError(400, "tool_call_id must be a string")
            item["tool_call_id"] = tool_call_id
            # Without the name a template searches every message for each result, and
            # names it by all calls of that id, later ones too.
            if tool_call_id in called:
                item["name"] = called[tool_call_id]
        normalized.append(item)
    if not has_user:
        raise APIError(400, "messages must include a user message")
    return normalized


def results_by_call(messages):
    """`messages` with each run of tool results in the order of the calls before it. The
    k-th result of an id belongs to its k-th call, any more to its last."""

    def place(result):
        own = places.get(result.get("tool_call_id"), [math.inf])
        return own.pop(0) if len(own) > 1 else own[0]

    ordered, places = [], {}
    for role, run in groupby(messages, key=lambda message: message["role"]):
        run = list(run)
        if role == "tool":
            run.sort(key=place)
        elif role == "assistant":
            places = {}
            calls = (call for turn in run for call in turn.get("tool_calls", ()))
            for index, call in enumerate(calls):
                places.setdefault(call.get("id"), []).append(index)
        ordered += run
    return ordered


def template_messages(messages):
    """Render a call whose arguments are not an object as text, not as a call, for a
    format that writes them one by one or inside an object."""
    result = []
    for message in messages:
        calls = message.get("tool_calls", [])
        if not any(isinstance(call["function"]["arguments"], str) for call in calls):
            result.append(message)
            continue
        turns = [{key: value for key, value in message.items() if key != "tool_calls"}]
        for call in calls:
            if not isinstance(call["function"]["arguments"], str):
                turns[-1].setdefault("tool_calls", []).append(call)
                continue
            function = json.dumps(call["function"], ensure_ascii=False)
            turns += (
                {"role": "assistant", "content": f"Incomplete tool call:\n{function}"},
                {"role": "assistant", "content": ""},
            )
        result += (
            turn
            for turn in turns
            if any(
                turn.get(key) for key in ("content", "reasoning_content", "tool_calls")
            )
        )
    return result
