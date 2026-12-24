"""Chat message normalization, which every API's request reaches."""

from __future__ import annotations

import json

from . import json_codec
from .documents import checked_file
from .errors import APIError

VISION_UNAVAILABLE = "this model is serving without vision"


def field_value(value, key, default):
    """`value`'s field `key`, or `default` where it is absent or null, as a
    null field is one left out."""
    field = value.get(key)
    return default if field is None else field


# Chat's and Responses' kinds of text part. An assistant's refusal is text it
# wrote, in a field of its own.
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


def media_urls(messages, kind):
    """The data URLs of the canonical parts of `kind`, the images'
    (image_url) or the videos' (video_url), in template render order:
    content parts in message order, images in document order."""
    return [
        part[kind]["url"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == kind
    ]


def image_soft_tokens(messages):
    """Each image's requested token budget, as image_urls orders them, or
    None for the server's (media_part)."""
    return [
        part["image_url"].get("max_soft_tokens")
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]


# OpenAI's image detail as a token budget for a tower that takes one: low its
# fewest, high its most, auto the server's.
DETAIL_SOFT_TOKENS = {"low": 70, "high": 1120, "auto": None}


def media_part(url, kind, options=None):
    """The canonical part of `kind` of the image (image_url) or the video
    (video_url) at `url`. An image's budget, where the request's image_url
    object (`options`) asks for one: max_soft_tokens, else its detail
    (DETAIL_SOFT_TOKENS). The frontend checks it against the served tower's
    choices."""
    if not isinstance(url, str):
        raise APIError(400, f"invalid {kind.removesuffix('_url')} content part")
    if kind != "image_url":
        return {"type": kind, kind: {"url": url}}
    options = options if isinstance(options, dict) else {}
    budget = options.get("max_soft_tokens")
    if budget is None:
        detail = options.get("detail")
        if detail is not None and detail not in DETAIL_SOFT_TOKENS:
            raise APIError(400, "image detail must be low, high or auto")
        budget = DETAIL_SOFT_TOKENS.get(detail)
    elif isinstance(budget, bool) or not isinstance(budget, int):
        raise APIError(400, "image max_soft_tokens must be an integer")
    part = {"url": url}
    if budget is not None:
        part["max_soft_tokens"] = budget
    return {"type": "image_url", "image_url": part}


def media_content(parts, *, apart):
    """Canonical parts, or their text when they carry no image or file and
    are not several text parts kept `apart`, for a template that frames each
    on its own (ChatTemplate.frames_text_parts). The dialects keep them
    apart; normalize_messages keeps them so or joins them, as the template
    takes them."""
    if (apart and len(parts) > 1) or any(part["type"] != "text" for part in parts):
        return parts
    return "".join(part["text"] for part in parts)


def _require_vision(modality, vision):
    """Reject image, PDF or video input before it is decoded or rendered."""
    if not vision:
        raise APIError(400, f"{modality} input is not supported: {VISION_UNAVAILABLE}")


def _user_content(content, vision, apart, video):
    """Text for plain user content; a canonical parts list when it carries
    images, PDFs or videos, so the chat template places each where the author
    put it, or is several text parts kept `apart` (media_content).

    The one place media is accepted or rejected: every API shape converts its
    image and PDF parts to image_url and file parts that reach this point
    before anything is decoded or rendered (documents.render_files renders
    the file parts once the whole request is checked). Videos come in Chat's
    parts alone, and only where the served family takes `video`."""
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
            parts.append(media_part(url, "image_url", image_url))
        elif kind in TEXT_PARTS:
            parts.append({"type": "text", "text": _part_text(part)})
        elif kind == "file":
            _require_vision("PDF", vision)
            data = checked_file(part.get("file"))
            parts.append({"type": "file", "file": {"file_data": data}})
        elif kind in ("video_url", "input_video", "video") and video:
            # Chat's part, and the template's other names for it, the URL in
            # the part's video_url or video field.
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
    """A history call's arguments: an object, as sent or as JSON text of one;
    otherwise their text, the string as sent or another value's JSON, which
    template_messages keeps as text, so that a conversation continues past a
    call the output limit cut or the model wrote wrong."""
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
    """The leading system messages' contents as one message's: their texts
    a blank line apart. A message whose text parts stay `apart` keeps them,
    the blank lines joining its first part to the text before it and its
    last to the text after it. Each part is joined once: a join at each
    message would copy the text so far again."""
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


def normalize_messages(
    messages, *, vision, frames_text_parts=False, video=False, think_separator=""
):
    """`messages` checked and in canonical form, each PDF a file part of its
    checked data, not yet rendered, and each video a video_url part where the
    served family takes `video`. The tools a system or developer message
    carries are a declaration of their own, {"role": "system", "tools":
    [...]}, ahead of its text, which is left out where it is empty. A
    message's text parts stay apart where `frames_text_parts`, for a
    template that frames each on its own (ChatTemplates.frames_text_parts),
    and are joined into its text otherwise; an assistant's reasoning is
    always text, without one `think_separator` at its end, which the
    template writes after it (ChatFormat.template_think_separator)."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "messages must be a non-empty array")
    normalized = []
    has_user = False
    # Whether a message of another role has come, and until then the system
    # message the others lead with and the contents it merges once one comes.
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
                # Responses instructions and developer items, or an Anthropic
                # system and a system message, lead as one system message.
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
            # Clients send an assistant's reasoning back as Splash's
            # reasoning_content or as reasoning text.
            reasoning = message.get("reasoning_content")
            if reasoning is None and isinstance(message.get("reasoning"), str):
                reasoning = message["reasoning"]
            if reasoning is not None:
                reasoning = _text_content(reasoning)
                if think_separator and reasoning.endswith(think_separator):
                    reasoning = reasoning[: -len(think_separator)]
                item["reasoning_content"] = reasoning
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
            item["tool_calls"] = calls
        if role == "tool" and message.get("tool_call_id") is not None:
            tool_call_id = message["tool_call_id"]
            if not isinstance(tool_call_id, str):
                raise APIError(400, "tool_call_id must be a string")
            item["tool_call_id"] = tool_call_id
        normalized.append(item)
    if not has_user:
        raise APIError(400, "messages must include a user message")
    return normalized


def template_messages(messages):
    """Keep a call whose arguments are text, not an object, as text, without
    presenting it as a complete call."""
    result = []
    for message in messages:
        calls = message.get("tool_calls", [])
        if not any(isinstance(call["function"]["arguments"], str) for call in calls):
            result.append(message)
            continue
        current = {key: value for key, value in message.items() if key != "tool_calls"}
        for call in calls:
            if not isinstance(call["function"]["arguments"], str):
                current.setdefault("tool_calls", []).append(call)
                continue
            if any(
                current.get(key)
                for key in ("content", "reasoning_content", "tool_calls")
            ):
                result.append(current)
            result.append(
                {
                    "role": "assistant",
                    "content": "Incomplete tool call:\n"
                    + json.dumps(call["function"], ensure_ascii=False),
                }
            )
            current = {"role": "assistant", "content": ""}
        if any(
            current.get(key) for key in ("content", "reasoning_content", "tool_calls")
        ):
            result.append(current)
    return result
