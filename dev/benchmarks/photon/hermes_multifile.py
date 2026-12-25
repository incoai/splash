"""Private replay policies, using only the task's public scope and smoke checks."""

from copy import deepcopy


def correct_smoke(smoke):
    key = "filter_latency_export"
    old = "assert prometheus_latency(m.snapshot(), stages=[]) == ''"
    if smoke[key].count(old) != 1:
        raise ValueError("Recheck fixture contract")
    return {**smoke, key: smoke[key].replace(old, old[:-2] + "[]")}


def scoped_tools(tools, prompt):
    scope = prompt.splitlines()[-1]
    if not scope.startswith("Allowed edits: "):
        return tools
    paths = scope.removeprefix("Allowed edits: ").split(", ")
    if len(paths) < 2 or not all(paths):
        return tools
    result = deepcopy(tools)
    patch = next(
        t["function"] for t in result if t["function"]["name"] == "apply_and_test"
    )
    fields = patch["parameters"]["properties"]
    item = fields["edits"]["items"]
    item["properties"]["path"] = {"type": "string", "enum": paths}
    fields["edits"]["minItems"] = 1
    patch["parameters"]["required"] = ["edits", "tests"]
    return result


def guide(prompt, smoke):
    return (
        prompt
        + "\nVisible integration check:\n"
        + smoke
        + "\nRead the listed files together. Verify how the caller uses the helper, "
        "including types, ordering and one-shot iterables. Use small unique anchors. "
        "Submit all needed edits together against the original files, with a compact "
        "unittest exercising both modules. After passing checks, call finish."
    )


def selection_query(task):
    """Keep the archive ranking invariant across the two arms."""
    original, marker, rest = task.partition("\nVisible integration check:\n")
    _, files, suffix = rest.rpartition("\nRepository files: ")
    if not marker or not files:
        raise ValueError("Expected the public task and repository listing")
    return original + files + suffix


def adaptive_messages(messages, smoke):
    """Replay one stable hint at the first matched failed patch, never in the prefix."""
    import json

    for i in range(3, len(messages)):
        prev, reply = messages[i - 1 : i + 1]
        if prev.get("role") != "assistant" or reply.get("role") != "tool":
            continue
        calls = prev.get("tool_calls")
        if (
            not isinstance(calls, list)
            or len(calls) != 1
            or not isinstance(calls[0], dict)
        ):
            continue
        call = calls[0]
        fn = call.get("function")
        if (
            not call.get("id")
            or call["id"] != reply.get("tool_call_id")
            or not isinstance(fn, dict)
            or fn.get("name") != "apply_and_test"
        ):
            continue
        try:
            result = json.loads(reply.get("content"))
        except (TypeError, ValueError):
            continue
        if not isinstance(result, dict) or "recovery" in result:
            continue
        if result.get("patch_error"):
            reason, hint = (
                "patch",
                "Reread the originals. Use short unique anchors and resubmit all edits together.",
            )
        elif result.get("smoke_pass") is False:
            reason, hint = (
                "integration",
                "Check the caller and helper together. Visible check:\n" + smoke,
            )
        elif result.get("smoke_pass") is True and result.get("own_tests_pass") is False:
            reason, hint = (
                "tests",
                "Compare your test expectations with the caller contract. Preserve coverage.\n"
                + smoke,
            )
        else:
            continue
        revised = {**reply, "content": json.dumps({**result, "recovery": hint})}
        return [*messages[:i], revised, *messages[i + 1 :]], reason
    return messages, None
