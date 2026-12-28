"""Only for the immutable two-module server fixture. Never read a model-supplied path."""

import ast
import json


def absolute(fragment, allowed, before="", after=""):
    source = before + fragment + after
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return fragment
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    changes = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level != 1:
            continue
        if node.module and node.module not in allowed:
            continue
        if not node.module and any(x.name not in allowed for x in node.names):
            continue
        pos = offsets[node.lineno - 1] + node.col_offset - len(before)
        prefix = "from ." + (node.module or "") + " import "
        if pos >= 0 and fragment.startswith(prefix, pos):
            changes.append((pos + 5, "server." if node.module else "server"))
    for pos, replacement in sorted(changes, reverse=True):
        fragment = fragment[:pos] + replacement + fragment[pos + 1 :]
    return fragment


def repair(turn, files):
    calls = turn.get("calls", [])
    if len(calls) != 1 or turn.get("finish") != "tool_calls" or not turn.get("done"):
        return
    fn = calls[0]["function"]
    if fn["name"] != "apply_and_test":
        return
    try:
        data = json.loads(fn["arguments"])
    except (TypeError, ValueError):
        return
    edits = data.get("edits") if isinstance(data, dict) else None
    if not isinstance(edits, list) or not edits:
        return
    allowed = {p.split("/")[-1].removesuffix(".py") for p in files}
    paths = imports = 0
    current = files.copy()
    for e in edits:
        if not isinstance(e, dict) or not isinstance(e.get("old"), str) or not e["old"]:
            return
        if "path" not in e:
            hits = [p for p, body in files.items() if e["old"] in body]
            if (
                len(hits) != 1
                or files[hits[0]].find(e["old"], files[hits[0]].find(e["old"]) + 1) >= 0
            ):
                return
            e["path"] = hits[0]
            paths += 1
        if (
            not isinstance(e["path"], str)
            or e["path"] not in files
            or not isinstance(e.get("new"), str)
        ):
            return
        body = current[e["path"]]
        if body.count(e["old"]) != 1:
            return
        before, _, after = body.partition(e["old"])
        new = absolute(e["new"], allowed, before, after)
        current[e["path"]] = before + new + after
        imports += new != e["new"]
        e["new"] = new
    if isinstance(data.get("tests"), str):
        tests = absolute(data["tests"], allowed)
        imports += tests != data["tests"]
        data["tests"] = tests
    if paths or imports:
        turn["repair"] = dict(paths=paths, imports=imports, original=fn["arguments"])
        fn["arguments"] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def looping(messages):
    seen = set()
    for m in reversed(messages[2:]):
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        if len(calls) != 1 or calls[0]["function"]["name"] not in ("search", "read"):
            break
        fn = calls[0]["function"]
        try:
            key = fn["name"], json.dumps(json.loads(fn["arguments"]), sort_keys=True)
        except (KeyError, ValueError, TypeError):
            break
        if key in seen:
            return True
        seen.add(key)
    return len(seen) >= 3


def assertion_feedback(text):
    if not isinstance(text, str) or len(text) <= 700:
        return text
    pos = text.find("AssertionError:")
    if pos < 0:
        return text[:470] + "\n[excerpt shortened]\n" + text[-190:]
    return (
        text[:100]
        + "\n[...]\n"
        + text[max(100, pos - 90) : pos + 320]
        + "\n[...]\n"
        + text[-120:]
    )


def recovery_choice(tail, choice):
    if tail[-1].get("role") != "tool":
        return choice
    try:
        data = json.loads(tail[-1]["content"])
    except (KeyError, TypeError, ValueError):
        return choice
    if (
        isinstance(data, dict)
        and data.get("recovery")
        and (data.get("smoke_pass") is False or data.get("own_tests_pass") is False)
    ):
        return {"type": "function", "function": {"name": "apply_and_test"}}
    return choice
