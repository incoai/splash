"""Opt-in changes to the private replay only. Never infer edit destinations."""

from copy import deepcopy


def bound_file(task):
    scope = task.splitlines()[-1]
    return scope.startswith("Allowed edits: ") and ", " not in scope


def remind(task):
    if bound_file(task):
        return task
    return (
        task
        + "\nNo file is preselected. Each apply_and_test edit must have three keys: "
        '"path", "old", "new". Copy the exact relative path from your read result '
        "into every edit, even for one file."
    )


def tool_contract(tools, task):
    if bound_file(task):
        return tools
    scoped = deepcopy(tools)
    patch = next(
        t["function"] for t in scoped if t["function"]["name"] == "apply_and_test"
    )
    patch["strict"] = True
    patch["description"] = (
        "Submit the complete patch against the original checkout and concise unittest tests. "
        "Use short unique old anchors from the original file. "
        "Every edit must include the repository-relative path of the file you inspected."
    )
    item = patch["parameters"]["properties"]["edits"]["items"]
    item["required"] = list(dict.fromkeys(["path", *item["required"]]))
    return scoped


def retry_hint(messages):
    last = messages[-1]
    if last["role"] != "user" or not last["content"].startswith(
        "Tool error: call exactly one tool with complete arguments"
    ):
        return messages
    return [
        *messages[:-1],
        {
            **last,
            "content": last["content"]
            + " The last response was incomplete or invalid. Send only one compact call. "
            "For edits, use a short unique anchor from the original file, change only "
            "what is needed and include a minimal regression test. Avoid full file rewrites.",
        },
    ]


def unique_read_path(trace, edits):
    """Shadow check only. No edits are applied and no tool output is changed."""
    if not isinstance(edits, list) or not edits:
        return None
    reads = {}
    for turn in trace:
        if (
            not turn["done"]
            or turn["finish"] != "tool_calls"
            or len(turn["calls"]) != 1
        ):
            continue
        fn = turn["calls"][0]["function"]
        if fn["name"] != "read":
            continue
        import json

        try:
            paths = json.loads(fn["arguments"])["paths"]
        except (ValueError, TypeError, KeyError):
            return None
        if (
            not isinstance(paths, list)
            or len(paths) != 1
            or not isinstance(paths[0], str)
        ):
            return None
        path = paths[0]
        text = turn.get("tool_result") or ""
        if not text.startswith(path + "\n") or any(
            p in ("", ".", "..") for p in path.split("/")
        ):
            return None
        reads[path] = text[len(path) + 1 :]
    if len(reads) != 1:
        return None
    path, text = next(iter(reads.items()))
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"old", "new"}:
            return None
        old = edit["old"]
        if (
            not isinstance(old, str)
            or not isinstance(edit["new"], str)
            or not old.strip()
            or text.count(old) != 1
        ):
            return None
    return path


def loop_hint(messages):
    """Do not discard attempts or supply answers. Warn on consecutive duplicate calls."""
    if len(messages) < 6 or messages[-1]["role"] != "tool":
        return messages
    a, b = messages[-4], messages[-2]
    if (
        a["role"] != "assistant"
        or b["role"] != "assistant"
        or messages[-3]["role"] != "tool"
    ):
        return messages
    first, last = a.get("tool_calls", []), b.get("tool_calls", [])
    if len(first) != 1 or len(last) != 1:
        return messages
    fn = first[0]["function"]
    if fn["name"] != "apply_and_test" or fn != last[0]["function"]:
        return messages
    return [
        *messages,
        {
            "role": "user",
            "content": "That identical patch was just attempted twice. Inspect the latest test result. "
            "If both checks passed, finish. Otherwise correct the failure before retrying.",
        },
    ]
