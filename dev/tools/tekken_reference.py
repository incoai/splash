#!/usr/bin/env python3
"""Prompt token ids of a Tekken v15 GGUF, Splash's beside its references'.

    python -m dev.tools.tekken_reference MODEL.gguf [--template FILE]

Reads the GGUF's header alone: its tokenizer and its chat template. Two
checks, over synthetic conversations:

- rendered: each conversation's ids as Splash prepares it, as the GGUF's own
  template renders it, as mistral-common encodes it, and as another template
  (--template, a .jinja file or a Python file that assigns CHAT_TEMPLATE)
  renders it;
- returned: a turn the model could write goes through the server, a client
  sends back what it received (verbatim, or its arguments parsed and written
  again without spaces, as JavaScript clients do), and the next prompt must
  begin with the ids of the first prompt and of the turn. Where it does not,
  the prefix cache ends at the first id that differs.

One logfmt line a comparison; a control with a known answer runs first, and
nothing else is printed where it fails.
"""

import argparse
import ast
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from dev.tests import server_fixtures as fixtures
from install import gguf
from server.chat_format import TEKKEN
from server.errors import APIError
from server.tekken import Tekken

TOOL_REV = 1
CONTEXT = 131_072


def tool(name, /, **properties):
    parameters = {
        "type": "object",
        "properties": {key: {"type": kind} for key, kind in properties.items()},
        "required": list(properties),
    }
    function = {"name": name, "description": f"Runs {name}", "parameters": parameters}
    return {"type": "function", "function": function}


def user(text):
    return {"role": "user", "content": text}


def system(text):
    return {"role": "system", "content": text}


def assistant(content="", reasoning=None, calls=()):
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = [
            {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
            for i, n, a in calls
        ]
    return message


def result(call_id, text):
    return {"role": "tool", "tool_call_id": call_id, "content": text}


TOOLS = [tool("bash", command="string"), tool("stock-data__load", name="string")]
LS = [("a", "bash", '{"command": "ls"}')]
CONVERSATIONS = {
    "user": ([user("What is 2+2?")], None),
    "ukrainian": ([user("Скільки буде 1234567 + 89?  Поясни.")], None),
    "system": ([system("Be brief."), user("Hi")], None),
    "tools": ([system("Be brief."), user("List files")], TOOLS),
    "bare-tool": (
        [user("Time?")],
        [{"type": "function", "function": {"name": "now"}}],
    ),
    "two-turns": ([user("Hi"), assistant("Hello!"), user("Bye")], None),
    "answer-ends-in-space": ([user("Hi"), assistant("Hello! "), user("Bye")], None),
    "reasoned": ([user("Hi"), assistant("Hello!", "Greet."), user("Bye")], None),
    "call": ([user("ls"), assistant("", "Run it.", LS), result("a", "x\ny")], TOOLS),
    "call-beside-text": (
        [user("ls"), assistant("Sure.", None, LS), result("a", "x")],
        TOOLS,
    ),
    "compact-arguments": (
        [
            user("ls"),
            assistant("", None, [("a", "bash", '{"command":"ls"}')]),
            result("a", "x"),
        ],
        TOOLS,
    ),
    "escaped-arguments": (
        [
            user("ls"),
            assistant(
                "", None, [("a", "bash", '{"command": "\\u0456 a\\/b", "n": 1e3}')]
            ),
            result("a", "x"),
        ],
        TOOLS,
    ),
    "results-swapped": (
        [
            user("ls"),
            assistant("", None, [*LS, ("b", "bash", '{"command": "pwd"}')]),
            result("b", "/"),
            result("a", "x"),
        ],
        TOOLS,
    ),
    "empty-result": ([user("ls"), assistant("", None, LS), result("a", "")], TOOLS),
    "agent-loop": (
        [
            system("s"),
            user("go"),
            assistant("", "one", LS),
            result("a", "x"),
            assistant("", "two", [("b", "stock-data__load", '{"name": "y"}')]),
            result("b", "z"),
            assistant("Done."),
            user("more"),
        ],
        TOOLS,
    ),
    "two-users": ([user("a"), user("b")], None),
    "two-assistants": (
        [user("a"), assistant("b"), assistant("c"), user("d")],
        None,
    ),
    "later-system": (
        [user("a"), assistant("b"), system("now c"), user("d")],
        None,
    ),
    "odd-name": (
        [
            user("ls"),
            assistant("", None, [("a", "bash.run ls", "{}")]),
            result("a", "no such tool"),
        ],
        TOOLS,
    ),
    "cut-arguments": (
        [
            user("ls"),
            assistant("", None, [("a", "bash", '{"command": "ls')]),
            result("a", "bad call"),
        ],
        TOOLS,
    ),
    "call-without-result": (
        [user("ls"), assistant("", None, LS), user("stop")],
        TOOLS,
    ),
    "empty-assistant": ([user("a"), assistant(""), user("b")], None),
}
CALL = '[TOOL_CALLS]bash[ARGS]{"command": "ls"}'
# Turns as the model writes them after a prompt that leaves the opening of
# its reasoning to it. A prompt that wrote "[THINK]" takes them without it.
TURNS = {
    "answer": "Hello!",
    "answer-ends-in-space": "Hello! ",
    "answer-begins-with-newline": "\nHello!",
    "reasoned-answer": "[THINK]Greet.[/THINK]Hello!",
    "reasoned-answer-after-newlines": "[THINK]Greet.\n[/THINK]\n\nHello!",
    "empty-reasoning": "[THINK][/THINK]Hello!",
    "call": CALL,
    "reasoned-call": "[THINK]Look.[/THINK]" + CALL,
    "call-after-text": "Let me look.\n" + CALL,
    "two-calls": CALL + '[TOOL_CALLS]bash[ARGS]{"command": "pwd"}',
    "compact-arguments": '[TOOL_CALLS]bash[ARGS]{"command":"ls"}',
    "indented-arguments": '[TOOL_CALLS]bash[ARGS]{\n  "command": "ls"\n}',
    "escaped-arguments": '[TOOL_CALLS]bash[ARGS]{"command": "\\u0456 a\\/b"}',
    "ukrainian-arguments": '[TOOL_CALLS]bash[ARGS]{"command": "echo їжак"}',
    "number-arguments": '[TOOL_CALLS]bash[ARGS]{"command": "ls", "n": 1.0}',
    "another-case": '[TOOL_CALLS]Bash[ARGS]{"command": "ls"}',
    "undeclared-name": '[TOOL_CALLS]bash.run[ARGS]{"command": "ls"}',
}


def template(source):
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)

    def refuse(message):
        raise jinja2.TemplateError(message)

    environment.globals["raise_exception"] = refuse
    return environment.from_string(source)


def template_source(path):
    if path.suffix != ".py":
        return path.read_text()
    return next(
        ast.literal_eval(node.value)
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.Assign) and node.targets[0].id == "CHAT_TEMPLATE"
    )


class Comparison:
    def __init__(self, tekken_json, templates):
        self.tokenizer = Tekken(tekken_json)
        self.common = MistralTokenizer.from_file(tekken_json)
        self.templates = templates
        self.app = self.harness().app

    def harness(self, *plans):
        harness = fixtures.Harness(
            fixtures.FakeRuntime(*plans),
            tokenizer=self.tokenizer,
            chat_format=TEKKEN,
            chat_templates=self.tokenizer,
            max_context=CONTEXT,
        )
        if not plans:
            harness.close()
        return harness

    @staticmethod
    def body(messages, tools, effort):
        body = fixtures.chat_body(messages=messages, reasoning_effort=effort)
        return body | ({"tools": tools} if tools else {})

    def splash(self, messages, tools, effort):
        body = self.body(messages, tools, effort)
        return list(self.app.prepare(body, deadline=fixtures.FOREVER).prompt_tokens)

    def references(self, messages, tools, effort):
        """Each reference's name and ids, or the error it refuses with. None
        of them has an effort of none."""
        effort = "low" if effort == "none" else effort

        def common():
            request = ChatCompletionRequest.from_openai(
                [dict(message) for message in messages],
                tools=tools,
                reasoning_effort=effort,
            )
            return self.common.encode_chat_completion(request).tokens

        def rendered(source):
            text = source.render(
                messages=messages,
                tools=tools,
                reasoning_effort=effort,
                bos_token="<s>",
                eos_token="</s>",
            )
            return self.tokenizer.encode(text, add_special_tokens=False)

        readers = {"mistral-common": common} | {
            name: lambda source=source: rendered(source)
            for name, source in self.templates.items()
        }
        for name, read in readers.items():
            try:
                yield name, read()
            except Exception as error:
                yield name, error

    def difference(self, ours, theirs):
        """logfmt of where two id lists part, with the text around it."""
        if ours == theirs:
            return f"same=true tokens={len(ours)}"
        at = next(
            (i for i, pair in enumerate(zip(ours, theirs)) if pair[0] != pair[1]),
            min(len(ours), len(theirs)),
        )
        near = [
            json.dumps(self.tokenizer.decode(ids[at : at + 8]), ensure_ascii=False)
            for ids in (ours, theirs)
        ]
        return (
            f"same=false tokens={len(ours)} reference_tokens={len(theirs)} at={at} "
            f"ours={near[0]} reference={near[1]}"
        )

    def written(self, prompt, turn):
        ids = self.tokenizer.encode(turn, add_special_tokens=False)
        # The prompt opened the reasoning, or opened and closed it.
        if prompt[-1] == ids[0] == 34:
            return ids[1:]
        return ids

    def returned(self, turn, effort, client, stream):
        """The first prompt and the turn, and the prompt that sends them back."""
        messages = [user("List files")]
        prompt = self.splash(messages, TOOLS, effort)
        ids = self.written(prompt, turn)
        harness = self.harness(fixtures.Plan([[token] for token in ids]))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    self.body(messages, TOOLS, effort)
                    | {"stream": stream, "max_tokens": 4096},
                )
        finally:
            harness.close()
        if status != 200:
            raise RuntimeError(f"status {status}")
        message = _streamed(payload) if stream else _whole(payload)
        for call in message.get("tool_calls", ()):
            if client == "javascript":
                value = json.loads(call["function"]["arguments"])
                call["function"]["arguments"] = json.dumps(
                    value, ensure_ascii=False, separators=(",", ":")
                )
        after = [
            result(call["id"], "ok") for call in message.get("tool_calls", ())
        ] or [user("Go on")]
        again = self.splash([*messages, message, *after], TOOLS, effort)
        return [*prompt, *ids, self.tokenizer.eos_token_id], again


def _whole(payload):
    message = json.loads(payload)["choices"][0]["message"]
    return {key: value for key, value in message.items() if value is not None}


def _streamed(payload):
    message = {"role": "assistant", "content": ""}
    for event in fixtures.stream_events(payload):
        for choice in event.get("choices", ()):
            delta = choice["delta"]
            for key in ("content", "reasoning_content"):
                if delta.get(key):
                    message[key] = message.get(key, "") + delta[key]
            for part in delta.get("tool_calls") or ():
                calls = message.setdefault("tool_calls", [])
                if part["index"] == len(calls):
                    calls.append(
                        {
                            "id": part["id"],
                            "type": "function",
                            "function": {
                                "name": part["function"]["name"],
                                "arguments": "",
                            },
                        }
                    )
                calls[part["index"]]["function"]["arguments"] += part["function"].get(
                    "arguments", ""
                )
    return message


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--template", type=Path, help="another template to compare")
    options = parser.parse_args()
    metadata = gguf.Metadata(options.model)
    templates = {"gguf": template(metadata.require("tokenizer.chat_template", str))}
    if options.template:
        templates["template"] = template(template_source(options.template))
    print(f"phase_start tool=tekken_reference tool_rev={TOOL_REV}")
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "tekken.json"
        path.write_bytes(gguf.tekken_files(metadata)["tokenizer/tekken.json"])
        compare = Comparison(path, templates)
    # Known: the pack's template says it mirrors mistral-common, so the two
    # agree on a plain question, and an id put into one of them is found.
    references = dict(compare.references([user("Hi")], None, "low"))
    common, own = references["mistral-common"], references["gguf"]
    planted = compare.difference([*common[:3], 34, *common[3:]], common)
    if common != own or "same=false" not in planted or " at=3 " not in planted:
        print("control=fail")
        return 1
    print("control=pass")
    differing = 0
    for effort in ("none", "low", "high"):
        for name, (messages, tools) in CONVERSATIONS.items():
            where = f"check=rendered effort={effort} case={name}"
            try:
                ours = compare.splash(messages, tools, effort)
            except APIError as error:
                print(f"{where} status={error.status} cause={str(error.__cause__)!r}")
                differing += 1
                continue
            for reference, theirs in compare.references(messages, tools, effort):
                if isinstance(theirs, Exception):
                    print(f"{where} reference={reference} refuses={str(theirs)!r}")
                    continue
                found = compare.difference(ours, theirs)
                differing += "same=false" in found
                print(f"{where} against={reference} {found}")
        for name, turn in TURNS.items():
            if effort == "none" and "[THINK]" in turn:
                continue
            for client in ("verbatim", "javascript"):
                for stream in (False, True):
                    where = (
                        f"check=returned effort={effort} case={name} "
                        f"client={client} stream={str(stream).lower()}"
                    )
                    try:
                        first, again = compare.returned(turn, effort, client, stream)
                    except (APIError, RuntimeError, ValueError) as error:
                        print(f"{where} error={str(error)!r}")
                        differing += 1
                        continue
                    found = compare.difference(again[: len(first)], first)
                    differing += "same=false" in found
                    print(f"{where} {found}")
    print(f"result tool_rev={TOOL_REV} differing={differing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
