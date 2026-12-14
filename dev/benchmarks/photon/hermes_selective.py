"""Opt-in policy for pinned, stateless multi-file edits only."""

import json
import os
import subprocess
from pathlib import Path

from hermes_archive_probe import Replay
from hermes_evidence import select
from hermes_multifile import scoped_tools


def cold_history(files):
    ENV = Path(os.environ["HERMES_BENCH_ENV"]).resolve(strict=True)
    helper = Path(__file__).with_name("hermes_cold_history.py")
    raw = subprocess.check_output(
        [ENV / "venv/bin/python", "-IB", helper, ENV / "workspace"],
        input=json.dumps(files),
        text=True,
        timeout=20,
        env={"PATH": os.defpath, "LANG": "en_US.UTF-8"},
    )
    return json.loads(raw)


def excerpt(text):
    if not isinstance(text, str) or len(text) <= 700:
        return text
    return text[:470] + "\n[excerpt shortened]\n" + text[-190:]


def compact(messages, focused=False, shorten=excerpt):
    """Keep the authoritative snapshot and call records. Bound only redundant feedback."""
    snapshot = messages[1]["content"].partition("\n\nTask: ")[0]
    seen = {}
    reads = set()
    output = list(messages)
    saved = duplicates = 0
    for i in range(3, len(messages)):
        prev, reply = messages[i - 1 : i + 1]
        if prev.get("role") != "assistant" or reply.get("role") != "tool":
            continue
        calls = prev.get("tool_calls") or []
        if (
            len(calls) != 1
            or not calls[0].get("id")
            or calls[0]["id"] != reply.get("tool_call_id")
        ):
            continue
        fn = calls[0]["function"]
        text = reply.get("content")
        if not isinstance(text, str) or text.startswith("Tool error:"):
            continue
        try:
            args = json.loads(fn["arguments"])
            if not isinstance(args, dict):
                continue
            if fn["name"] == "read" and len(text) > 3000:
                paths = args.get("paths")
                if (
                    not isinstance(paths, list)
                    or not paths
                    or not all(isinstance(p, str) and p for p in paths)
                ):
                    continue
                chunks = (
                    text.split("\n\n" + paths[1] + "\n", 1)
                    if len(paths) == 2
                    else [text]
                )
                if len(paths) != len(chunks) or not text.startswith(paths[0] + "\n"):
                    continue
                chunks[0] = chunks[0][len(paths[0]) + 1 :]
                if not all(
                    body and ("## " + path + "\n" + body) in snapshot
                    for path, body in zip(paths, chunks)
                ):
                    continue
                new = (
                    "Exact files already in pinned snapshot. Use original anchors under: "
                    + ", ".join(paths)
                )
                if focused and tuple(paths) not in reads:
                    from hermes_read_focus import focus

                    task = messages[1]["content"].rpartition("\n\nTask: ")[2]
                    task = task.partition("\nVisible integration check:\n")[0]
                    new = "\n\n".join(
                        focus(p, body, task) for p, body in zip(paths, chunks)
                    )
                reads.add(tuple(paths))
            elif fn["name"] == "apply_and_test":
                data = json.loads(text)
                if (
                    not isinstance(data, dict)
                    or not {"patch_error", "smoke_pass", "own_tests_pass"}
                    <= data.keys()
                ):
                    continue
                key = json.dumps(args, sort_keys=True)
                if (
                    data["smoke_pass"] is True
                    and data["own_tests_pass"] is True
                    and not data["patch_error"]
                ):
                    continue
                seen[key] = seen.get(key, 0) + 1
                for field in ("own_tests_detail", "smoke_detail", "patch_error"):
                    if field in data:
                        data[field] = shorten(data[field])
                if seen[key] > 1:
                    duplicates += 1
                    data["recovery"] = (
                        "Repeated failed patch. Inspect the failing assertion against the "
                        "caller contract. Change the patch or test expectation without removing coverage."
                    )
                new = json.dumps(data, separators=(",", ":"))
            else:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        output[i] = {**reply, "content": new}
        saved += len(text.encode()) - len(new.encode())
    return output, saved, duplicates


class Guard:
    """Cache visible failed test runs only for an immutable isolated task."""

    def __init__(self, grader):
        self.grader = grader
        self.failed = {}
        self.skips = 0
        self.last_applied = []

    def grade(self, task, encoded):
        key = json.dumps(json.loads(encoded), sort_keys=True)
        if key in self.failed:
            self.skips += 1
            result = self.failed[key].copy()
        else:
            result = self.grader.grade(task, encoded)
        if "edits" in result:
            self.last_applied = [{"patch": json.loads(encoded), "visible": result}]
        if (
            result.get("trusted_pass") is False
            or result.get("generated_tests_pass") is False
        ):
            self.failed[key] = result.copy()
        return result


class Selective(Replay):
    def __init__(self, archive, endpoint, key, send, candidate, thread, focused=False):
        self.focused = focused
        super().__init__(archive, 8192, endpoint, key, send)
        self.candidate = candidate
        self.thread = thread

    def complete(self, api, headers, model, messages, deadline, tools, direct, choice):
        import time

        initial = messages[1]["content"]
        if initial not in self.rendered:
            start = time.monotonic()
            prefix, marker, task = initial.rpartition("\n\nTask: ")
            if not marker:
                raise ValueError("Missing task")
            history = cold_history(self.files)
            archive = "\n\n".join(f"### {p}:1\n{s}" for p, s in history.items())
            before = self.count(archive)
            if self.candidate and before > self.budget:
                from hermes_multifile import selection_query

                query = (
                    selection_query(task)
                    if "\nVisible integration check:\n" in task
                    else task
                )
                selected = select(query, self.spans, self.budget, self.count)
                if selected:
                    archive = selected
            self.rendered[initial] = (
                "Older reference reads only:\n"
                + archive
                + "\n\n"
                + prefix
                + marker
                + task
            )
            self.measurements.append(
                {
                    "archive_tokens": self.count(archive),
                    "pruned_tokens": before,
                    "prepare_s": time.monotonic() - start,
                }
            )
        original_choice = choice
        tail = messages
        files = getattr(self.thread, "repair_files", None)
        recovery = files and getattr(self.thread, "recovery", False)
        if self.candidate:
            from hermes_repair import assertion_feedback

            tail, self.thread.saved, duplicates = compact(
                messages, self.focused, assertion_feedback if recovery else excerpt
            )
            if self.focused:
                from hermes_read_focus import repeated_discovery

                if repeated_discovery(messages):
                    choice = {
                        "type": "function",
                        "function": {"name": "apply_and_test"},
                    }
            if (
                duplicates
                and tail[-1].get("role") == "tool"
                and '"recovery":' in tail[-1]["content"]
            ):
                choice = {"type": "function", "function": {"name": "search"}}
            if duplicates >= 3:
                raise RepeatedFailure("Three duplicate failed patches")
        switched = None
        if files and getattr(self.thread, "adaptive_retry", False):
            from hermes_adaptive_recovery import recover

            tail, fallback, switched = recover(messages, tail, files, original_choice)
            if switched is not None:
                choice = fallback
                self.thread.saved = sum(
                    len(m["content"].encode()) - len(n["content"].encode())
                    for m, n in zip(messages, tail)
                    if m.get("role") == "tool"
                )
        rendered = [
            messages[0],
            {**messages[1], "content": self.rendered[initial]},
            *tail[2:],
        ]
        schema = scoped_tools(tools, initial)
        if files and self.candidate:
            from hermes_repair import looping, recovery_choice, repair

            if duplicates and recovery:
                choice = recovery_choice(tail, choice)
            from hermes_tool_contract import tool_contract

            schema = tool_contract(schema, initial)
            patch = next(
                t["function"]
                for t in schema
                if t["function"]["name"] == "apply_and_test"
            )
            patch["description"] += (
                " Use absolute server imports in both edits and tests. "
                "Never omit path. Include all files in one complete patch."
            )
            if looping(messages):
                choice = {"type": "function", "function": {"name": "apply_and_test"}}
        turn = self.send(
            api, headers, model, rendered, deadline, schema, direct, choice
        )
        if files:
            repair(turn, files)
        if switched is not None:
            turn["adaptive_recovery_at"] = switched
        self.thread.turns.append(turn)
        return turn


class RepeatedFailure(Exception):
    pass
