"""Time a streamed tool call after a reproducible read of an in-memory file.

Run against one local server, or compare four such runs in ABBA order.
Only the last assistant turn is generated. No model output is ever executed.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import secrets
from dataclasses import dataclass
from pathlib import Path

from dev.benchmarks import abba
from dev.benchmarks.serving import clients

PATH = "labels.py"


def tool(name, description, *fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {field: {"type": "string"} for field in fields},
                "required": list(fields),
            },
        },
    }


TOOLS = [
    tool("read", "Read the complete file.", "path"),
    tool(
        "edit",
        "Replace the unique exact occurrence of oldText in the file with newText.",
        "path",
        "oldText",
        "newText",
    ),
]


@dataclass(frozen=True)
class Case:
    name: str
    source: str
    function: str
    replacement: str | None


def cases():
    # Move the same function across >4096 characters, keeping the file size fixed.
    others = "\n\n\n".join(
        f"def label_group_{i}(record):\n"
        f'    group = record.get("group", "group-{i}")\n'
        "    return group.strip().lower()"
        for i in range(48)
    )
    for kind, separator in (
        ("plain", '" - "'),
        ("escaped", r'" \"東京\" \\ "'),
    ):
        function = f"""def label_order(record):
    name = record.get("name", "").strip()
    if not name:
        name = "unknown"
    parts = [name]
    for key in ("region", "city", "district"):
        value = record.get(key, "").strip()
        if value:
            parts.append(value)
    separator = {separator}
    label = separator.join(parts)
    if record.get("active"):
        return label
    return label.lower()"""
        replacement = function.replace("label.lower()", "label.upper()")
        for distance, blocks in (
            ("near", (others, function)),
            ("far", (function, others)),
        ):
            source = "\n\n\n".join(blocks) + "\n"
            yield Case(f"{kind}-{distance}", source, function, replacement)
            if kind == "plain" and distance == "near":
                yield Case("read-only", source, function, None)


def request(case, model):
    task = (
        "Return only the complete label_order function verbatim, in a single "
        "Python fenced code block. Do not edit anything."
        if case.replacement is None
        else "In label_order, change the final return from label.lower() to "
        "label.upper(). Call edit once with the complete function as oldText "
        "and the complete updated function as newText. Preserve every other "
        "character. Output only the tool call."
    )
    return {
        "model": model,
        "messages": [
            {"role": "user", "content": f"Read {PATH} and tell me when you're ready."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_read",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": json.dumps({"path": PATH}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_read", "content": case.source},
            {"role": "assistant", "content": f"I've read {PATH} and I'm ready."},
            {"role": "user", "content": f"Use the file you just read. {task}"},
        ],
        "tools": TOOLS,
        "temperature": 0,
        "reasoning_effort": "none",
        "max_tokens": 768,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def grade(case, stream):
    """Return the first error or None. Apply edits only to the exact read result."""
    if not stream.ok:
        return f"HTTP {stream.status}: {stream.error_body}"
    text = "".join(stream.text).strip()
    if case.replacement is None:
        if stream.finish_reason != "stop" or stream.calls:
            return "expected a complete answer without tools"
        if text != f"```python\n{case.function}\n```":
            return "wrong function in read-only answer"
        return None
    if stream.finish_reason != "tool_calls" or len(stream.calls) != 1 or text:
        return "expected exactly one finished tool call without prose"
    call = stream.calls[0]
    if call["function"]["name"] != "edit":
        return f"expected edit, got {call['function']['name']!r}"
    if not call.get("id"):
        return "missing edit call id"
    try:
        args = json.loads(call["function"]["arguments"], object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        return "invalid arguments JSON"
    if (
        not isinstance(args, dict)
        or args.keys() != {"path", "oldText", "newText"}
        or not all(isinstance(value, str) for value in args.values())
        or args["path"] != PATH
    ):
        return "wrong path or arguments"
    old, new = args["oldText"], args["newText"]
    start = case.source.find(old)
    if not old or start < 0 or case.source.find(old, start + 1) >= 0:
        return "oldText must occur exactly once"
    if old not in (case.function, case.function + "\n"):
        return "oldText must be the whole function"
    actual = case.source[:start] + new + case.source[start + len(old) :]
    if actual != case.source.replace(case.function, case.replacement, 1):
        return "wrong file after applying newText"
    return None


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def measure(port, case, model):
    body = request(case, model)
    row = {"case": case.name, "model": model, "request": digest(body)}
    body["cache_salt"] = secrets.token_hex(16)
    try:
        stream = clients.Stream(port, json.dumps(body))
    except (OSError, http.client.HTTPException, ValueError) as error:
        return {**row, "error": f"{type(error).__name__}: {error}"}

    error = grade(case, stream)
    reply = stream.message()
    # Call ids vary from request to request. Keep the actual argument strings.
    reply["tool_calls"] = [call["function"] for call in stream.calls]
    row.update(
        reply=digest(reply),
        finish=stream.finish_reason,
        prompt_tokens=stream.usage.get("prompt_tokens"),
        cached_tokens=clients.dig(stream.usage, "prompt_tokens_details.cached_tokens"),
        completion_tokens=stream.usage.get("completion_tokens"),
        decode_tokens=clients.dig(stream.metrics, "decode.tokens"),
        decode_ms=clients.dig(stream.metrics, "request_latency.first_token_to_done_ms"),
        wall_ms=1000 * (stream.ended - stream.sent),
        speculation=stream.metrics.get("speculation"),
    )
    if error:
        row["error"] = error
        row["answer"] = reply
    elif clients.token_count(row["cached_tokens"]) != 0:
        row["error"] = "expected a cold prompt"
    elif (
        not all(
            clients.token_count(row[key])
            for key in ("prompt_tokens", "completion_tokens", "decode_tokens")
        )
        or row["decode_tokens"] >= row["completion_tokens"]
        or not abba.positive(row["decode_ms"])
        or not abba.positive(row["wall_ms"])
    ):
        row["error"] = "missing or invalid token counts or times"
    else:
        row["decode_tps"] = 1000 * row["decode_tokens"] / row["decode_ms"]
    return row


def run(port, samples):
    model = clients.served_model(port)
    return [measure(port, case, model) for _ in range(samples) for case in cases()]


def compare(rounds):
    """Compare only identical, complete runs, including the read-only control."""
    names = [case.name for case in cases()]
    samples, remainder = divmod(len(rounds[0]), len(names))
    if (
        not samples
        or remainder
        or any([row["case"] for row in rows] != names * samples for rows in rounds)
    ):
        raise ValueError("different or incomplete case lists")
    results = {}
    for name in names:
        groups = [[row for row in rows if row["case"] == name] for rows in rounds]
        rows = [row for group in groups for row in group]
        if any("error" in row for row in rows):
            raise ValueError(f"{name}: failed sample")
        for key in (
            "request",
            "reply",
            "finish",
            "prompt_tokens",
            "completion_tokens",
            "decode_tokens",
        ):
            if len({row[key] for row in rows}) != 1:
                raise ValueError(f"{name}: different {key}")
        speed = abba.compare(
            [
                [row["decode_ms"] / row["decode_tokens"] for row in group]
                for group in groups
            ]
        )
        results[name] = {
            "baseline_tps": 1000 / speed["baseline"],
            "candidate_tps": 1000 / speed["candidate"],
            "ms_per_decode_token": speed,
            "wall_ms": abba.compare(
                [[row["wall_ms"] for row in group] for group in groups]
            ),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    record = commands.add_parser(
        "run", help="stream all cases against a loopback server"
    )
    record.add_argument("--port", type=int, required=True)
    record.add_argument("--samples", type=int, default=3)
    check = commands.add_parser("compare", help="compare runs in A B B A order")
    check.add_argument("files", type=Path, nargs=4)
    args = parser.parse_args()
    if args.command == "run":
        if args.samples < 1:
            parser.error("--samples must be positive")
        rows = run(args.port, args.samples)
        print(json.dumps(rows, indent=2))
        return int(any("error" in row for row in rows))
    try:
        results = compare([json.loads(path.read_text()) for path in args.files])
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    print(json.dumps(results, indent=2))
    return int(
        any(not result["ms_per_decode_token"]["pass"] for result in results.values())
    )


if __name__ == "__main__":
    raise SystemExit(main())
