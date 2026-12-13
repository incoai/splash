"""Request-only adapter for local Hermes coding sessions. No tool execution."""

import hashlib
import json

from hermes_evidence import select, source_spans

GUIDE = (
    " Use the exact path and a unique anchor from a current read. Check callers in other files, "
    "preserve imports and verify the change with targeted tests. After a mismatch, reread the "
    "affected lines before submitting a different edit. Never remove coverage to pass a test."
)


def parsed(raw):
    if not isinstance(raw, str) or len(raw) > 500_000:
        return {}
    try:
        obj = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    return obj if isinstance(obj, dict) else {}


def pair(messages, i):
    prev, reply = messages[i - 1 : i + 1]
    calls = prev.get("tool_calls")
    if (
        prev.get("role") != "assistant"
        or reply.get("role") != "tool"
        or not isinstance(calls, list)
        or len(calls) != 1
        or not isinstance(calls[0], dict)
        or not calls[0].get("id")
        or calls[0]["id"] != reply.get("tool_call_id")
    ):
        return None, {}
    fn = calls[0].get("function")
    if not isinstance(fn, dict):
        return None, {}
    return fn.get("name"), parsed(fn.get("arguments"))


def adapt(request):
    """Return a copy for the wire only. Keep original history available for recovery."""
    tools, messages = request.get("tools"), request.get("messages")
    if (
        not isinstance(tools, list)
        or not isinstance(messages, list)
        or not all(isinstance(m, dict) for m in messages)
    ):
        return None
    names = {
        t["function"].get("name")
        for t in tools
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    }
    if not {"patch", "read_file"} <= names:
        return None
    last = next(
        (
            i
            for i in reversed(range(len(messages)))
            if messages[i].get("role") == "user"
        ),
        None,
    )
    if last is None or not isinstance(messages[last].get("content"), str):
        return None
    query = messages[last]["content"][:2048]
    if not query.strip():
        return None
    schema = list(tools)
    for i, tool in enumerate(tools):
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name") == "patch":
            desc = fn.get("description") or ""
            if not isinstance(desc, str) or desc.endswith(GUIDE):
                return None
            schema[i] = dict(tool, function=dict(fn, description=desc + GUIDE))
    out = list(messages)
    reason = "edit guidance"
    seen = set()
    for i in range(last + 1, len(messages)):
        name, args = pair(messages, i)
        if name not in ("patch", "terminal", "read_file", "search_files"):
            continue
        data = parsed(messages[i].get("content"))
        if name in ("terminal", "patch") and (
            not data
            or data.get("error")
            or data.get("success") is False
            or data.get("exit_code", 0) != 0
        ):
            return dict(request, tools=schema), "full feedback recovery"
        if name in ("patch", "terminal"):
            seen.clear()
        if (
            name in ("read_file", "search_files")
            and args
            and data
            and not data.get("error")
        ):
            key = (
                name,
                json.dumps(args, sort_keys=True),
                hashlib.sha256(messages[i]["content"].encode()).digest(),
            )
            if key in seen and len(messages[i]["content"]) > 3000:
                out[i] = dict(
                    messages[i],
                    content=json.dumps(
                        {
                            "notice": "Identical result already in this turn. Use it or narrow the range."
                        }
                    ),
                )
                reason = "duplicate feedback"
            seen.add(key)
    # Retain the two latest old reads and all current-turn results. Source
    # spans retain Hermes line gutters. Never consult the filesystem.
    budget = 8192
    reads = 0
    scanned = 0
    for i in range(last - 1, 0, -1):
        name, args = pair(messages, i)
        path = args.get("path")
        if (
            name != "read_file"
            or not isinstance(path, str)
            or not path
            or len(path) > 512
        ):
            continue
        reads += 1
        if reads <= 2:
            continue
        data = parsed(messages[i].get("content"))
        body = data.get("content")
        if (
            data.get("error")
            or data.get("is_binary")
            or data.get("is_image")
            or not isinstance(body, str)
            or len(body) < 6000
            or data.get("photon_excerpt")
        ):
            continue
        scanned += len(body)
        if scanned > 512_000 or budget < 512 or body.count("\n") > 12_000:
            break
        # UTF-8 byte cap is conservative without a local tokenizer.
        excerpt = select(
            query, source_spans({path: body}), budget, lambda s: len(s.encode())
        )
        if not excerpt or len(excerpt) >= len(body):
            continue
        budget -= len(excerpt.encode())
        replacement = dict(
            data,
            content=excerpt,
            truncated=True,
            photon_excerpt=True,
            hint="Historical excerpts. Use the original line gutters and reread before edits.",
        )
        out[i] = dict(messages[i], content=json.dumps(replacement, ensure_ascii=False))
        reason = "selected history"
    return dict(request, tools=schema, messages=out), reason
