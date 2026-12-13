"""Select bounded, verbatim code ranges from a read already present in full."""

import re


def focus(path, body, task):
    if len(body) <= 3200:
        return path + "\n" + body
    terms = set(
        re.findall(r"[a-zA-Z_]\w{4,}", task.partition("\nRepository files:")[0])
    )
    lines = body.splitlines(keepends=True)
    matches = [
        (len(set(re.findall(r"[a-zA-Z_]\w+", line)) & terms), i)
        for i, line in enumerate(lines)
    ]
    candidates = sorted(((-score, i) for score, i in matches if score))
    keep = set()
    size = 0
    for _, center in candidates[:12]:
        for i in (
            center,
            center + 1,
            center - 1,
            center + 2,
            center - 2,
            center + 3,
            center + 4,
        ):
            if i < 0 or i >= len(lines) or i in keep or size + len(lines[i]) > 2400:
                continue
            keep.add(i)
            size += len(lines[i])
    if not keep:
        return path + "\n" + body
    output = [path + " (excerpts, full text in pinned snapshot)\n"]
    last = -1
    for i in sorted(keep):
        if i > last + 1:
            output.append("...\n")
        output.append(lines[i])
        last = i
    return "".join(output)


def repeated_discovery(messages):
    count = 0
    for m in reversed(messages[2:]):
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        if len(calls) != 1 or calls[0]["function"]["name"] not in ("read", "search"):
            break
        count += 1
    return count >= 4
