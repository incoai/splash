"""Where a generated Gemma 4 turn and its re-rendering part, in token ids:
the model's output after the generation prompt (what the KV cache holds)
against the next request's prompt, rendered from what the server returned
for that output (its reasoning split and calls read) and a tool result.
Reads the tokenizer and chat_template.jinja of MODEL_DIR, never weights.

    HF_HUB_OFFLINE=1 python -m dev.tools.gemma4_reasoning_roundtrip MODEL_DIR
"""

import sys
from pathlib import Path
from types import SimpleNamespace

from dev.tests.server.test_gemma4_format import project, split
from server import frontend
from server.chat_format import GEMMA4
from server.chat_messages import normalize_messages, template_messages
from server.chat_templates import template_options
from server.latency import LatencyMetrics
from server.tokenization import PromptTokenizer

Q = '<|"|>'
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Weather of a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["city"],
            },
        },
    }
]
ASK = {"role": "user", "content": "What is the weather in Lviv?"}
CALL = f"<|tool_call>call:weather{{city:{Q}Lviv{Q},days:3}}<tool_call|>"


def main(model_dir):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompts = PromptTokenizer(tokenizer, GEMMA4.message_boundary, 32768)
    source = (Path(model_dir) / "chat_template.jinja").read_text()
    host = SimpleNamespace(
        tokenizer=tokenizer, prompt_tokenizer=prompts, latencies=LatencyMetrics()
    )
    apply = frontend.Frontend._apply_chat_template.__get__(host)
    # As the server prepares a request; absent before the round-trip fix.
    separator = (
        {"think_separator": GEMMA4.template_think_separator}
        if hasattr(GEMMA4, "template_think_separator")
        else {}
    )

    def render(messages, thinking):
        options = template_options(
            reasoning_effort=None,
            preserve_thinking=None,
            tools=TOOLS,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        return frontend.unquoted(apply(messages, source, options)[0])

    def normalize(messages):
        return template_messages(
            normalize_messages(
                messages, vision=False, frames_text_parts=False, **separator
            )
        )

    def returned(generated, starts_in_reasoning):
        parts = split(generated, thinking=starts_in_reasoning)
        content, calls, _ = project(parts.get("content", ""))
        message = {"role": "assistant", "content": content}
        if parts.get("reasoning_content"):
            message["reasoning_content"] = parts["reasoning_content"]
        if calls:
            message["tool_calls"] = [
                {"id": f"c{index}", **call} for index, call in enumerate(calls)
            ]
        return message

    def name(ids):
        return " ".join(f"{i}:{tokenizer.convert_ids_to_tokens(i)!r}" for i in ids)

    def compare(label, generated, thinking, expect_whole=None, history=(), after=()):
        history = [ASK, *history]
        prompt = render(normalize(history), thinking)
        cache = prompts.tokens(prompt + generated)
        if generated.endswith("<tool_call|>"):
            cache.append(50)
        sent = returned(generated, prompt.endswith(GEMMA4.think_open))
        messages = [*history, sent, *after]
        if sent.get("tool_calls"):
            messages.append({"role": "tool", "tool_call_id": "c0", "content": "sunny"})
        again = prompts.tokens(render(normalize(messages), thinking))
        at = next(
            (i for i, (a, b) in enumerate(zip(cache, again)) if a != b),
            min(len(cache), len(again)),
        )
        whole = at == len(cache)
        print(f"{label}: reasoning returned {sent.get('reasoning_content')!r}")
        if whole:
            print(f"  whole cache reused, {len(cache)} tokens")
        else:
            print(f"  parts at {at} of {len(cache)}")
            print(f"    cache  {name(cache[at - 1 : at + 3])}")
            print(f"    prompt {name(again[at - 1 : at + 3])}")
        if expect_whole is not None and whole != expect_whole:
            raise SystemExit(f"control failed: {label}")

    compare("control: call without reasoning", CALL, True, expect_whole=True)
    for n in (1, 2, 3):
        newlines = "\n" * n
        compare(
            f"N={n} with a call",
            f"<|channel>thought\nCheck the city.{newlines}<channel|>{CALL}",
            True,
        )
    compare("N=0 with a call", f"<|channel>thought\nCheck.<channel|>{CALL}", True)
    compare(
        "arguments out of key order",
        "<|channel>thought\nGo.\n\n<channel|>"
        f"<|tool_call>call:weather{{days:3,city:{Q}Lviv{Q}}}<tool_call|>",
        True,
    )
    compare(
        "a float argument",
        "<|channel>thought\nGo.\n\n<channel|>"
        f"<|tool_call>call:weather{{city:{Q}Lviv{Q},days:3.0}}<tool_call|>",
        True,
    )
    compare(
        "text before the call",
        f"<|channel>thought\nGo.\n\n<channel|>Let me look.{CALL}",
        True,
    )
    compare(
        "space after a separator",
        "<|channel>thought\nGo.\n\n<channel|>"
        f"<|tool_call>call:weather{{city: {Q}Lviv{Q}}}<tool_call|>",
        True,
    )
    compare(
        "two calls",
        f"<|channel>thought\nGo.\n\n<channel|>{CALL}{CALL}",
        True,
    )
    compare("thinking off: empty channel, then a call", CALL, False)
    first = returned(f"<|channel>thought\nCheck.\n\n<channel|>{CALL}", False)
    first["tool_calls"][0]["id"] = "c0"
    result = {"role": "tool", "tool_call_id": "c0", "content": "sunny"}
    compare(
        "after a tool result: reasoning then answer, then the next question",
        "Sunny there.\n\n<channel|>It is sunny.<turn|>",
        True,
        history=(first, result),
        after=({"role": "user", "content": "And tomorrow?"},),
    )
    compare(
        "after a tool result: empty channel, then a call",
        f"<channel|>{CALL}",
        True,
        history=(first, result),
    )
    compare(
        "after a tool result: reasoning then answer, the turn's end",
        "Sunny there.\n\n<channel|>It is sunny.<turn|>",
        True,
        history=(first, result),
    )
    compare(
        "after a tool result: blank line after the channel",
        "Done.\n<channel|>\n\nIt is sunny.<turn|>",
        True,
        history=(first, result),
    )


if __name__ == "__main__":
    main(sys.argv[1])
