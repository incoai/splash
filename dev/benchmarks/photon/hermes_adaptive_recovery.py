"""Recover failed two-file edits without invalidating an already cached prefix."""

import json


def failure(messages, i):
    prev, reply = messages[i - 1 : i + 1]
    calls = prev.get("tool_calls") or []
    if (
        prev.get("role") != "assistant"
        or reply.get("role") != "tool"
        or len(calls) != 1
        or not calls[0].get("id")
        or calls[0]["id"] != reply.get("tool_call_id")
    ):
        return None
    fn = calls[0].get("function") or {}
    if fn.get("name") != "apply_and_test":
        return None
    try:
        result = json.loads(reply["content"])
        patch = json.loads(fn["arguments"])
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(result, dict) or not isinstance(patch, dict):
        return None
    if (
        result.get("patch_error")
        or result.get("smoke_pass") is False
        or result.get("own_tests_pass") is False
    ):
        return result, patch
    return None


def source_context(files, patch):
    edits = patch.get("edits")
    if not isinstance(edits, list):
        return ""
    seen = set()
    parts = []
    for e in edits:
        if not isinstance(e, dict):
            continue
        p, old = e.get("path"), e.get("old")
        if (
            not isinstance(p, str)
            or p in seen
            or p not in files
            or not isinstance(old, str)
            or not old
        ):
            continue
        body = files[p]
        if body.count(old) != 1:
            continue
        seen.add(p)
        start = body.index(old)
        left = body.rfind("\n", 0, start) + 1
        right = body.find("\n", start + min(len(old) + 200, 620))
        parts.append(p + "\n" + body[left : len(body) if right < 0 else right][:820])
    return "\n".join(parts)


def recover(messages, tail, files, original_choice):
    for i in range(3, len(messages)):
        match = failure(messages, i)
        if match is None:
            continue
        result, patch = match
        context = source_context(files, patch)
        # Reconstruct the same suffix at every turn. Restore raw Hermes tool
        # results from the failure onwards, without replacing earlier reads.
        tip = (
            "Use the original snapshot. Compare actual and expected against the public contract. "
            "Submit a changed full patch with both modules and meaningful tests. "
            "Do not repeat a failed patch or search for a symbol you are adding."
        )
        result["retry_guidance"] = tip
        if context:
            result["original_source"] = context
        reply = dict(messages[i], content=json.dumps(result, separators=(",", ":")))
        rebuilt = [*tail[:i], reply, *messages[i + 1 :]]
        return rebuilt, original_choice, i
    return tail, original_choice, None
