import json
import random
import re
import unittest
from unittest import mock

from dev.tests.server_fixtures import (
    FakeRuntime,
    FakeTokenizer,
    Harness,
    PassthroughStreamer,
    Plan,
    byte_backend,
    chat_body,
    response_events,
    responses_body,
)
from dev.tests.tool_output import project, streamed_arguments, streamed_text
from server import backend as backend_api
from server import chat_messages
from server import output as model_output
from server.chat_format import (
    INKLING2_JSON,
    QWEN,
    QWEN_XML,
    THINK_END,
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
)
from server.dialects import responses
from server.tool_schema import (
    MAX_NAME_LENGTH,
    ToolPolicy,
    normalize_tools,
)

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
TOOL = {"type": "function", "function": {"name": "weather", "parameters": SCHEMA}}


def events(payload):
    return [
        json.loads(line[6:])
        for line in payload.decode().splitlines()
        if line.startswith("data: {")
    ]


def weather_call(city):
    return (
        "<tool_call>\n<function=weather>\n<parameter=city>\n"
        f"{city}\n</parameter>\n</function>\n</tool_call>"
    )


PARIS, ROME = weather_call("Paris"), weather_call("Rome")


def weather_policy():
    return ToolPolicy(
        schemas={"weather": SCHEMA},
        required=False,
        parallel=True,
        strict=frozenset(),
        constrained=False,
    )


def character_tokenizer(text):
    """A tokenizer with one token per character of `text`, or per piece of a
    list of them, and the token of each."""
    tokenizer = FakeTokenizer()
    tokenizer.fragments = dict(enumerate(dict.fromkeys(text), 1))
    tokenizer.backend_tokenizer = byte_backend(tokenizer.fragments)
    return tokenizer, {value: key for key, value in tokenizer.fragments.items()}


def character_harness(text, reason="stop", size=1):
    """A server whose model writes `text`, `size` characters per token."""
    pieces = [text[at : at + size] for at in range(0, len(text), size)]
    tokenizer, token_ids = character_tokenizer(pieces)
    return Harness(
        FakeRuntime(Plan([[token_ids[piece]] for piece in pieces], reason=reason)),
        tokenizer=tokenizer,
        max_context=8192,
    )


def weather_request(path, stream, thinking):
    """A request to `path` that offers the weather tool."""
    effort = "high" if thinking else "none"
    body = {"model": "test-model", "stream": stream}
    if path == "/v1/responses":
        return body | {
            "input": "Paris",
            "reasoning": {"effort": effort},
            "tools": [{"type": "function", **TOOL["function"]}],
        }
    body |= {"messages": [{"role": "user", "content": "Paris"}], "max_tokens": 4096}
    if path == "/v1/messages":
        return body | {
            "thinking": {"type": "enabled", "budget_tokens": 2048}
            if thinking
            else {"type": "disabled"},
            "tools": [{"name": "weather", "input_schema": SCHEMA}],
        }
    return body | {"reasoning_effort": effort, "tools": [TOOL]}


def respond(path, text, stream, thinking, reason="stop", size=1):
    """The status and body of the response to a weather request whose model
    writes `text`, `size` characters per token."""
    harness = character_harness(text, reason, size)
    try:
        status, _, payload = harness.request(
            "POST", path, weather_request(path, stream, thinking)
        )
    finally:
        harness.close()
    return status, payload


def append_run(items, kind, value):
    if items and items[-1][0] == kind:
        items[-1] = (kind, items[-1][1] + value)
    else:
        items.append((kind, value))


def chat_output(payload, stream):
    """The reasoning, text and call arguments of a chat completion, in
    stream order when it streams, and its finish reason."""
    if not stream:
        choice = json.loads(payload)["choices"][0]
        message = choice["message"]
        items = [
            (kind, message[field])
            for kind, field in (("reasoning", "reasoning_content"), ("text", "content"))
            if message.get(field)
        ]
        for call in message.get("tool_calls", []):
            items.append(("call", call["function"]["arguments"]))
        return items, choice["finish_reason"]
    items, finish = [], None
    for chunk in events(payload):
        for choice in chunk["choices"]:
            delta = choice["delta"]
            for kind, field in (
                ("reasoning", "reasoning_content"),
                ("text", "content"),
            ):
                if delta.get(field):
                    append_run(items, kind, delta[field])
            for call in delta.get("tool_calls", []):
                if "name" in call["function"]:
                    items.append(("call", ""))
                append_run(items, "call", call["function"].get("arguments", ""))
            finish = choice.get("finish_reason") or finish
    return items, finish


def responses_output(payload, stream):
    """The reasoning, text and call arguments of a response in output
    order, and its status; a stream's are those its last event reports."""
    response = events(payload)[-1]["response"] if stream else json.loads(payload)
    items = []
    for item in response["output"]:
        if item["type"] == "function_call":
            items.append(("call", item["arguments"]))
        else:
            kind = "reasoning" if item["type"] == "reasoning" else "text"
            items.append((kind, item["content"][0]["text"]))
    return items, response["status"]


def messages_output(payload, stream):
    """The thinking, text and tool input of a message in block order, and
    its stop reason."""
    kinds = {"thinking": "reasoning", "text": "text", "tool_use": "call"}
    if not stream:
        message = json.loads(payload)
        items = []
        for block in message["content"]:
            value = (
                json.dumps(block["input"], separators=(",", ":"))
                if block["type"] == "tool_use"
                else block[block["type"]]
            )
            items.append((kinds[block["type"]], value))
        return items, message["stop_reason"]
    fields = {
        "thinking_delta": "thinking",
        "text_delta": "text",
        "input_json_delta": "partial_json",
    }
    items, stop = [], None
    for event in events(payload):
        if event["type"] == "content_block_start":
            items.append((kinds[event["content_block"]["type"]], ""))
        elif event["type"] == "content_block_delta":
            field = fields.get(event["delta"]["type"])
            if field is not None:
                items[-1] = (items[-1][0], items[-1][1] + event["delta"][field])
        elif event["type"] == "message_delta":
            stop = event["delta"]["stop_reason"]
    return items, stop


def text_runs(projected):
    """The runs of text and the names of calls in stream order."""
    runs = []
    for kind, value in projected:
        if kind == "content":
            append_run(runs, "text", value)
        elif "name" in value["function"]:
            runs.append(("call", value["function"]["name"]))
    return runs


def visible_outside_calls(text):
    """The visible characters of `text` outside complete calls, without an
    unfinished call or a partial tag at its end."""
    parts = re.split(r"<tool_call>.*?</tool_call>", text, flags=re.S)
    unfinished = parts[-1].find(TOOL_CALL_OPEN)
    if unfinished >= 0:
        parts[-1] = parts[-1][:unfinished]
    else:
        parts[-1] = model_output.hold_partial(parts[-1], TOOL_CALL_OPEN, THINK_END)[0]
    return re.sub(r"\s", "", "".join(parts))


# An opening that names no function, as its name holds a line break.
NO_CALL = "<tool_call>\n<function=a\nb>\n</function>\n</tool_call>"


class ReasoningAroundCallsTests(unittest.TestCase):
    """A model may call a tool in its think block without closing it: the
    text after the call is reasoning until the block closes."""

    # Outputs that start in the reasoning, and the runs each reads as, a call
    # by its city.
    OUTPUTS = (
        # Two calls in one block, then its close, an answer and a call.
        (
            f"Plan.\n{PARIS}\nNow Rome.\n{ROME}\n</think>\n\nMild.\n{PARIS}",
            [
                ("reasoning", "Plan.\n"),
                ("call", "Paris"),
                ("reasoning", "\nNow Rome."),
                ("call", "Rome"),
                ("text", "Mild.\n"),
                ("call", "Paris"),
            ],
        ),
        # A block that never closes keeps its text, as reasoning, beside its
        # calls; it has none where only whitespace surrounds them.
        (
            f"Plan.{PARIS}\nNow Rome.\n{ROME}Both <mild>.</thi",
            [
                ("reasoning", "Plan."),
                ("call", "Paris"),
                ("reasoning", "\nNow Rome."),
                ("call", "Rome"),
                ("reasoning", "\nBoth <mild>.</thi"),
            ],
        ),
        (
            f"Plan.{PARIS}\n{ROME}\n",
            [("reasoning", "Plan."), ("call", "Paris"), ("call", "Rome")],
        ),
        # A call that starts the output, and a close right after one. The
        # newlines after the close go, but for those after another call.
        (
            f"{PARIS}</think>\n\nMild.",
            [("call", "Paris"), ("text", "Mild.")],
        ),
        (
            f"{PARIS}</think>\n\n{ROME}\nMild.",
            [("call", "Paris"), ("call", "Rome"), ("text", "\nMild.")],
        ),
        # After a block closed before its call, text is the answer's, and a
        # later close is dropped, as ever.
        (
            f"Plan.</think>\n\nFirst Paris.{PARIS}\nNow Rome.</think>{ROME}",
            [
                ("reasoning", "Plan."),
                ("text", "First Paris."),
                ("call", "Paris"),
                ("text", "\nNow Rome."),
                ("call", "Rome"),
            ],
        ),
        # An opening that names no function is no call: an output without a
        # call keeps its answer as text though its block never closes.
        (f"Plan.{NO_CALL}Mild.", [("reasoning", "Plan."), ("text", NO_CALL + "Mild.")]),
        (
            f"Plan.{PARIS}Now Rome.{NO_CALL}Mild.</think>",
            [
                ("reasoning", "Plan."),
                ("call", "Paris"),
                ("reasoning", "Now Rome."),
                ("text", NO_CALL + "Mild."),
            ],
        ),
    )

    @staticmethod
    def read(text, cuts, incomplete=False):
        """The runs `text` reads as, arriving in pieces that end at `cuts`."""
        splitter = model_output.ReasoningSplitter(True, True, QWEN)
        projector = model_output.StreamingToolCallProjector(
            weather_policy(), "test", syntax=QWEN_XML, streaming=True
        )
        runs = []

        def take(read):
            for kind, value in read:
                if kind != "tool":
                    append_run(
                        runs, "text" if kind == "content" else "reasoning", value
                    )
                elif "name" in value["function"]:
                    runs.append(("call", ""))
                else:
                    append_run(runs, "call", value["function"]["arguments"])

        for start, end in zip([0, *cuts], [*cuts, len(text)]):
            for field, piece in splitter.put(text[start:end]):
                take(
                    projector.put(piece, splitter.interrupted)
                    if field == "content"
                    else [(field, piece)]
                )
        content, calls, owed = projector.finish(incomplete)
        take(owed)
        return runs, content, len(calls)

    @staticmethod
    def cities(runs):
        return [
            (kind, json.loads(value)["city"] if kind == "call" else value)
            for kind, value in runs
        ]

    def test_the_parser_reads_it_however_the_text_is_cut(self):
        for text, expected in self.OUTPUTS:
            cuts = [
                *([at] for at in range(1, len(text))),
                *(range(size, len(text), size) for size in range(1, len(text) + 1)),
            ]
            for cut in cuts:
                with self.subTest(text=text, cut=cut):
                    runs, content, calls = self.read(text, cut)
                    self.assertEqual(self.cities(runs), expected)
                    self.assertEqual(
                        content, "".join(v for k, v in expected if k == "text")
                    )
                    self.assertEqual(calls, sum(k == "call" for k, _ in expected))

    def test_every_protocol_returns_it_streamed_or_not(self):
        for path, parse, done in (
            ("/v1/chat/completions", chat_output, "tool_calls"),
            ("/v1/responses", responses_output, "completed"),
            ("/v1/messages", messages_output, "tool_use"),
        ):
            for text, expected in self.OUTPUTS:
                for stream in (False, True):
                    for size in (1, 7, len(text)):
                        with self.subTest(
                            path=path, text=text, stream=stream, size=size
                        ):
                            status, payload = respond(
                                path, text, stream, True, size=size
                            )
                            self.assertEqual(status, 200, payload)
                            runs, finish = parse(payload, stream)
                            whole = expected
                            if path == "/v1/chat/completions" and not stream:
                                # One message: its reasoning, its text, its
                                # calls.
                                whole = [
                                    (kind, value)
                                    for kind in ("reasoning", "text")
                                    if (
                                        value := "".join(
                                            v for k, v in expected if k == kind
                                        )
                                    )
                                ] + [run for run in expected if run[0] == "call"]
                            self.assertEqual(self.cities(runs), whole)
                            if any(kind == "call" for kind, _ in expected):
                                self.assertEqual(finish, done)

    def test_a_cut_in_the_reasoning_after_a_call_ends_it_there(self):
        text = f"Plan.{PARIS}\nNow Rome.</thi"
        expected = [
            ("reasoning", "Plan."),
            ("call", "Paris"),
            ("reasoning", "\nNow Rome."),
        ]
        runs, content, calls = self.read(text, range(1, len(text)), incomplete=True)
        self.assertEqual((self.cities(runs), content, calls), (expected, "", 1))
        for path, parse, done in (
            ("/v1/chat/completions", chat_output, "length"),
            ("/v1/responses", responses_output, "incomplete"),
            ("/v1/messages", messages_output, "max_tokens"),
        ):
            with self.subTest(path=path):
                status, payload = respond(path, text, True, True, reason="length")
                self.assertEqual(status, 200, payload)
                runs, finish = parse(payload, True)
                self.assertEqual((self.cities(runs), finish), (expected, done))
                if path == "/v1/responses":
                    output = events(payload)[-1]["response"]["output"]
                    self.assertEqual(
                        [item["status"] for item in output],
                        ["completed", "completed", "incomplete"],
                    )

    def test_a_call_that_is_not_returned_ends_the_reasoning(self):
        # A held call whose arguments are no JSON object is the text the
        # model wrote: with it and all after it the answer begins, as after
        # an opening that names no function. No format whose model calls in
        # its reasoning writes its arguments as JSON, so the projector alone
        # reads one here.
        rejected = (
            "<|message_model|>weather<|content_invoke_tool_json|>[1]<|end_message|>"
        )
        projector = model_output.StreamingToolCallProjector(
            weather_policy(), "test", syntax=INKLING2_JSON
        )
        events = projector.put(rejected, True) + projector.put("Mild.")
        content, calls, owed = projector.finish(False)
        self.assertEqual(streamed_text(events + owed), rejected + "Mild.")
        self.assertEqual((content, calls), (rejected + "Mild.", []))
        self.assertFalse(projector.reasoning)

    def test_whitespace_after_a_call_is_held_in_pieces(self):
        # Whitespace held until text follows it would be copied by every put
        # if each joined it, quadratic in its length.
        projector = model_output.StreamingToolCallProjector(
            weather_policy(), "test", syntax=QWEN_XML
        )
        projector.put(PARIS, True)
        for _ in range(64):
            self.assertEqual(projector.put("\n"), [])
        self.assertEqual(projector.reasoning_space, ["\n"] * 64)
        self.assertEqual(
            projector.put("Rome."), [("reasoning_content", "\n" * 64 + "Rome.")]
        )

    def test_the_next_turn_renders_it_in_its_think_block(self):
        # The items of the response, sent back, are one assistant turn whose
        # reasoning holds all of its block and whose text the answer alone.
        text, _ = self.OUTPUTS[0]
        _, payload = respond("/v1/responses", text, False, True)
        messages, _ = responses.normalize_input(
            None, [{"role": "user", "content": "Paris"}, *json.loads(payload)["output"]]
        )
        self.assertEqual(len(messages), 2)
        turn = messages[1]
        self.assertEqual(turn["reasoning_content"], "Plan.\n\nNow Rome.")
        self.assertEqual(turn["content"], "Mild.\n")
        self.assertEqual(len(turn["tool_calls"]), 3)


class SeededRandomChunkStreamer(PassthroughStreamer):
    def __init__(self, tokenizer, callback, *args):
        super().__init__(tokenizer, callback)
        self.random = random.Random(20260821)

    def put_tokens(self, token_ids):
        text = self.tokenizer.decode(token_ids)
        while text:
            length = self.random.randint(1, 4)
            self.callback(text[:length])
            text = text[length:]


class PartialToolOutputTests(unittest.TestCase):
    def test_only_the_longest_unfinished_marker_stays_pending(self):
        hold = model_output.hold_partial
        self.assertEqual(hold("ok<<<", "<<a", "<<<b"), ("ok", "<<<"))
        self.assertEqual(hold("ok<<", "<<", "<<a"), ("ok", "<<"))
        self.assertEqual(hold("ok<<a", "<<", "<<a"), ("ok<<a", ""))
        self.assertEqual(hold("ok<", "<"), ("ok<", ""))

    def harness(self, *plans):
        value = Harness(FakeRuntime(*plans))
        self.addCleanup(value.close)
        return value

    def test_tool_only_whitespace_is_absent_in_every_protocol(self):
        call = weather_call("Paris")
        for path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
            for stream in (False, True):
                for thinking in (False, True):
                    with self.subTest(path=path, stream=stream, thinking=thinking):
                        text = (
                            ("reason</think>" if thinking else "")
                            + " \n"
                            + call
                            + "\n\t"
                            + call
                            + "\n"
                        )
                        harness = character_harness(text)
                        try:
                            status, _, payload = harness.request(
                                "POST", path, weather_request(path, stream, thinking)
                            )
                            self.assertEqual(status, 200, payload)
                            if stream:
                                rows = events(payload)
                                self.assertFalse(
                                    any("error" in row for row in rows), rows
                                )
                                if path == "/v1/chat/completions":
                                    deltas = [
                                        row["choices"][0]["delta"]
                                        for row in rows
                                        if row.get("choices")
                                    ]
                                    self.assertFalse(
                                        any(delta.get("content") for delta in deltas)
                                    )
                                    self.assertEqual(
                                        sum(
                                            "name" in call["function"]
                                            for delta in deltas
                                            for call in delta.get("tool_calls", [])
                                        ),
                                        2,
                                    )
                                elif path == "/v1/responses":
                                    self.assertFalse(
                                        any(
                                            row["type"] == "response.output_text.delta"
                                            for row in rows
                                        )
                                    )
                                    self.assertEqual(
                                        [
                                            item["type"]
                                            for item in rows[-1]["response"]["output"]
                                            if item["type"] != "reasoning"
                                        ],
                                        ["function_call", "function_call"],
                                    )
                                else:
                                    blocks = [
                                        row["content_block"]
                                        for row in rows
                                        if row["type"] == "content_block_start"
                                    ]
                                    self.assertEqual(
                                        [
                                            block["type"]
                                            for block in blocks
                                            if block["type"] != "thinking"
                                        ],
                                        ["tool_use", "tool_use"],
                                    )
                            else:
                                result = json.loads(payload)
                                if path == "/v1/chat/completions":
                                    message = result["choices"][0]["message"]
                                    self.assertIsNone(message["content"])
                                    self.assertEqual(len(message["tool_calls"]), 2)
                                elif path == "/v1/responses":
                                    self.assertEqual(
                                        [
                                            item["type"]
                                            for item in result["output"]
                                            if item["type"] != "reasoning"
                                        ],
                                        ["function_call", "function_call"],
                                    )
                                else:
                                    self.assertEqual(
                                        [
                                            item["type"]
                                            for item in result["content"]
                                            if item["type"] != "thinking"
                                        ],
                                        ["tool_use", "tool_use"],
                                    )
                        finally:
                            harness.close()

    def test_newlines_after_think_end_do_not_start_the_answer_in_any_protocol(self):
        # Models write "\n</think>\n\n" before the answer, as their chat
        # template lays out a turn. Whether each output thinks, and its text:
        outputs = (
            (True, "why\n</think>\n\nHi\n\nyou"),
            (True, "why\n</think>\n \n\tHi"),
            (True, "why\n</think>\n\n"),
            (True, "why\n</think>"),
            (False, "\n\nHi"),
        )
        protocols = {
            "/v1/chat/completions": chat_output,
            "/v1/responses": responses_output,
            "/v1/messages": messages_output,
        }
        tokenizer, token_ids = character_tokenizer("".join(t for _, t in outputs))
        for path, parse in protocols.items():
            for stream in (False, True):
                for tools in (False, True):
                    with self.subTest(path=path, stream=stream, tools=tools):
                        harness = Harness(
                            FakeRuntime(
                                *(
                                    Plan([[token_ids[char]] for char in text])
                                    for _, text in outputs
                                )
                            ),
                            tokenizer=tokenizer,
                            max_context=8192,
                        )
                        answers = []
                        try:
                            for thinking, _ in outputs:
                                request = weather_request(path, stream, thinking)
                                if not tools:
                                    del request["tools"]
                                status, _, payload = harness.request(
                                    "POST", path, request
                                )
                                self.assertEqual(status, 200, payload)
                                answers.append(parse(payload, stream)[0])
                        finally:
                            harness.close()
                        self.assertEqual(
                            answers[0], [("reasoning", "why\n"), ("text", "Hi\n\nyou")]
                        )
                        # Only newlines are dropped.
                        self.assertEqual(
                            answers[1], [("reasoning", "why\n"), ("text", " \n\tHi")]
                        )
                        # Newlines alone after </think> are no answer.
                        self.assertEqual(answers[2], answers[3])
                        # Without thinking, leading newlines are the model's own.
                        self.assertEqual(answers[4], [("text", "\n\nHi")])

    def test_reasoning_splitter_starts_the_answer_however_the_text_is_cut(self):
        text = "why\n</think>\n\nHi\n\nyou"
        for size in range(1, len(text) + 1):
            with self.subTest(size=size):
                splitter = model_output.ReasoningSplitter(True)
                parts = [
                    part
                    for offset in range(0, len(text), size)
                    for part in splitter.put(text[offset : offset + size])
                ]
                parts += splitter.finish()
                self.assertTrue(all(value for _, value in parts), parts)
                self.assertEqual(
                    [
                        "".join(value for kind, value in parts if kind == field)
                        for field in ("reasoning_content", "content")
                    ],
                    ["why\n", "Hi\n\nyou"],
                )

    def test_a_call_interrupts_the_reasoning_where_a_call_may_follow(self):
        # The splitter hands a call in the reasoning, and all after it, to
        # the projector as the answer's. Where no call may follow, the tag is
        # reasoning text.
        text = "why<tool_call>\n<function=weather>\n</function>\n</tool_call>"
        for tool_calls, expected in ((True, ["why", text[3:]]), (False, [text, ""])):
            for size in range(1, len(text) + 1):
                with self.subTest(tool_calls=tool_calls, size=size):
                    splitter = model_output.ReasoningSplitter(True, tool_calls, QWEN)
                    parts = [
                        part
                        for offset in range(0, len(text), size)
                        for part in splitter.put(text[offset : offset + size])
                    ]
                    parts += splitter.finish()
                    self.assertEqual(
                        [
                            "".join(value for kind, value in parts if kind == field)
                            for field in ("reasoning_content", "content")
                        ],
                        expected,
                    )

    def test_a_think_end_in_the_answer_is_dropped_however_the_text_is_cut(self):
        # Only the tag goes, the newlines around it stay, and <think> is text.
        text = "Content here.</think>More content.\n</think>\nEnd <think>kept"
        expected = "Content here.More content.\n\nEnd <think>kept"
        for policy in (None, weather_policy()):
            for size in range(1, len(text) + 1):
                with self.subTest(tools=policy is not None, size=size):
                    content, calls, projected = project(text, policy, size=size)
                    self.assertEqual((content, calls), (expected, []))
                    self.assertEqual(streamed_text(projected), expected)

    def test_a_think_end_stays_in_tool_arguments_and_in_json(self):
        text = "Sure.</think>" + weather_call("Par</think>is")
        for size in range(1, len(text) + 1):
            with self.subTest(size=size):
                content, calls, projected = project(text, weather_policy(), size=size)
                self.assertEqual(content, "Sure.")
                self.assertEqual(
                    [json.loads(call["function"]["arguments"]) for call in calls],
                    [{"city": "Par</think>is"}],
                )
        # A structured answer's JSON is data, with tools or without.
        answer = '{"note": "a</think>b"}'
        for policy in (None, weather_policy()):
            projector = model_output.StreamingToolCallProjector(
                policy, "json", structured=True, syntax=QWEN_XML
            )
            events = projector.put(answer)
            content, calls, owed = projector.finish(False)
            self.assertEqual((content, calls), (answer, []))
            self.assertEqual(streamed_text(events + owed), answer)

    def test_a_cut_answer_drops_only_a_trailing_partial_think_end(self):
        # As with tools: a partial tag the limit cut is dropped, and one an
        # answer ended with is its text.
        for incomplete, expected in ((False, "Done.</thi"), (True, "Done.")):
            content, _, projected = project(
                "Done.</thi", None, incomplete=incomplete, size=1
            )
            self.assertEqual(content, expected)
            self.assertEqual(streamed_text(projected), expected)

    def test_a_think_end_after_the_reasoning_is_dropped_in_any_protocol(self):
        # Whether each output thinks, its text, and its reasoning and text
        # as every protocol returns them, streamed or not, with tools offered
        # or not.
        outputs = (
            (
                True,
                "Reasoning here.</think>Content here.</think>More content.",
                [
                    ("reasoning", "Reasoning here."),
                    ("text", "Content here.More content."),
                ],
            ),
            (
                True,
                "why\n</think>\n\nA\n</think>\nB",
                [("reasoning", "why\n"), ("text", "A\n\nB")],
            ),
            # With thinking off, the template ended the reasoning in the prompt.
            (False, "Hi</think> there", [("text", "Hi there")]),
        )
        protocols = {
            "/v1/chat/completions": chat_output,
            "/v1/responses": responses_output,
            "/v1/messages": messages_output,
        }
        tokenizer, token_ids = character_tokenizer("".join(t for _, t, _ in outputs))
        for path, parse in protocols.items():
            for stream in (False, True):
                for tools in (False, True):
                    with self.subTest(path=path, stream=stream, tools=tools):
                        harness = Harness(
                            FakeRuntime(
                                *(
                                    Plan([[token_ids[char]] for char in text])
                                    for _, text, _ in outputs
                                )
                            ),
                            tokenizer=tokenizer,
                            max_context=8192,
                        )
                        try:
                            for thinking, _, expected in outputs:
                                request = weather_request(path, stream, thinking)
                                if not tools:
                                    del request["tools"]
                                status, _, payload = harness.request(
                                    "POST", path, request
                                )
                                self.assertEqual(status, 200, payload)
                                self.assertEqual(parse(payload, stream)[0], expected)
                        finally:
                            harness.close()

    def test_a_think_end_after_a_call_is_dropped_in_any_protocol(self):
        # A </think> after the reasoning's is dropped outside a call, and
        # stays inside its arguments.
        text = "why</think>Sure.</think>" + weather_call("Par</think>is") + "</think>"
        for path, parse in (
            ("/v1/chat/completions", chat_output),
            ("/v1/responses", responses_output),
            ("/v1/messages", messages_output),
        ):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    status, payload = respond(path, text, stream, True)
                    self.assertEqual(status, 200, payload)
                    items = parse(payload, stream)[0]
                    self.assertEqual(
                        [(kind, value) for kind, value in items if kind != "call"],
                        [("reasoning", "why"), ("text", "Sure.")],
                    )
                    self.assertEqual(
                        [json.loads(value) for kind, value in items if kind == "call"],
                        [{"city": "Par</think>is"}],
                    )

    def test_projector_preserves_whitespace_without_a_tool(self):
        for text in (" \n\t", " \nhello \t\n"):
            for incomplete in (False, True):
                content, calls, projected = project(
                    text, None, incomplete=incomplete, size=1
                )
                self.assertEqual((content, calls), (text, []))
                self.assertEqual(streamed_text(projected), text)

    def test_every_json_prefix_can_be_returned_in_tool_history(self):
        objects = [
            {"city": '北京😀\\"\n'},
            {"a": True, "b": False, "c": None, "d": [-1.25e-19, 2, {"e": 0}]},
        ]
        for value in objects:
            for ascii_only in (True, False):
                text = json.dumps(value, ensure_ascii=ascii_only)
                # An empty string is a complete call without arguments.
                for end in range(1, len(text)):
                    arguments = text[:end]
                    with self.subTest(arguments=arguments):
                        call = {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call",
                                    "type": "function",
                                    "function": {
                                        "name": "weather",
                                        "arguments": arguments,
                                    },
                                }
                            ],
                        }
                        normalized = chat_messages.normalize_messages(
                            [
                                call,
                                {"role": "user", "content": "Continue"},
                            ],
                            vision=True,
                        )
                        actual = normalized[0]["tool_calls"][0]["function"]
                        self.assertEqual(actual["arguments"], arguments)

    def test_chat_cut_call_ends_as_each_mode_ends_one(self):
        # A call the token limit cuts is no call in a complete response; a
        # stream, which sent the call as the model wrote it, ends it with
        # the arguments it sent. The finish reason is the limit in both.
        harness = self.harness(
            Plan([[13]], reason="length"), Plan([[13]], reason="length")
        )
        body = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "weather"}],
            "tools": [TOOL],
            "reasoning_effort": "none",
            "max_tokens": 16,
        }
        status, _, raw = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, raw)
        choice = json.loads(raw)["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertNotIn("tool_calls", choice["message"])
        status, _, raw = harness.request(
            "POST", "/v1/chat/completions", {**body, "stream": True}
        )
        self.assertEqual(status, 200, raw)
        chunks = events(raw)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        streamed = "".join(
            call.get("function", {}).get("arguments", "")
            for item in chunks
            if item["choices"]
            for call in item["choices"][0]["delta"].get("tool_calls", [])
        )
        self.assertEqual(streamed, '{"city":"Par')

    def test_responses_drop_a_cut_call_and_continue(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                harness = self.harness(Plan([[13]], reason="length"), Plan([[4]]))
                body = {
                    "model": "test-model",
                    "input": "weather",
                    "stream": stream,
                    "reasoning": {"effort": "none"},
                    "tools": [{"type": "function", **TOOL["function"]}],
                    "max_output_tokens": 16,
                }
                status, _, raw = harness.request("POST", "/v1/responses", body)
                self.assertEqual(status, 200, raw)
                response = events(raw)[-1]["response"] if stream else json.loads(raw)
                self.assertEqual(response["status"], "incomplete")
                calls = [
                    (item["status"], item["arguments"])
                    for item in response["output"]
                    if item["type"] == "function_call"
                ]
                # A stream ends the call it started incomplete; a complete
                # response leaves it out.
                self.assertEqual(
                    calls, [("incomplete", '{"city":"Par')] if stream else []
                )
                status, _, raw = harness.request(
                    "POST",
                    "/v1/responses",
                    {
                        "model": "test-model",
                        "previous_response_id": response["id"],
                        "input": "Continue.",
                        "reasoning": {"effort": "none"},
                        "max_output_tokens": 16,
                    },
                )
                self.assertEqual(status, 200, raw)
                self.assertEqual(json.loads(raw)["status"], "completed")
                status, _, stored = harness.request(
                    "GET", "/v1/responses/" + response["id"]
                )
                self.assertEqual(status, 200, stored)
                self.assertEqual(json.loads(stored)["output"], response["output"])

    def test_anthropic_preserves_closed_calls_without_fabricating_partial_input(self):
        for tokens, expected in (([[13]], []), ([[5], [13]], [{"city": "Paris"}])):
            with self.subTest(tokens=tokens):
                harness = self.harness(Plan(tokens, reason="length"))
                status, _, raw = harness.request(
                    "POST",
                    "/v1/messages",
                    {
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "weather"}],
                        "thinking": {"type": "disabled"},
                        "max_tokens": 16,
                        "tools": [{"name": "weather", "input_schema": SCHEMA}],
                    },
                )
                self.assertEqual(status, 200, raw)
                response = json.loads(raw)
                self.assertEqual(response["stop_reason"], "max_tokens")
                self.assertTrue(response["content"])
                self.assertEqual(
                    [
                        item["input"]
                        for item in response["content"]
                        if item["type"] == "tool_use"
                    ],
                    expected,
                )

    def test_complete_and_partial_calls_survive_arbitrary_chunk_boundaries(self):
        tokenizer = FakeTokenizer()
        text = tokenizer.fragments[5] + tokenizer.fragments[13]
        policy = weather_policy()
        expected = None
        for size in (1, 3, 17, len(text)):
            result = project(text, policy, "owned", incomplete=True, size=size)[:2]
            if expected is None:
                expected = result
            self.assertEqual(result, expected)
        self.assertEqual(
            [call["function"]["arguments"] for call in expected[1]],
            ['{"city":"Paris"}'],
        )

    def test_typed_parameter_value_keeps_pending_bounded(self):
        # A JSON value held whole until its close would be rescanned and
        # copied by every put, quadratic in its length.
        schema = {"type": "object", "properties": {"items": {"type": "array"}}}
        policy = ToolPolicy(
            schemas={"store": schema},
            required=False,
            parallel=True,
            strict=frozenset(),
            constrained=False,
        )
        items = ["x" * 100] * 2048
        text = (
            "<tool_call>\n<function=store>\n<parameter=items>\n"
            + json.dumps(items)
            + "\n</parameter>\n</function>\n</tool_call>"
        )
        projector = model_output.StreamingToolCallProjector(
            policy, "typed", syntax=QWEN_XML
        )
        projected = []
        for offset in range(0, len(text), 4):
            projected += projector.put(text[offset : offset + 4])
            if projector.state == "value":
                # No longer than the longest end of a value.
                self.assertLess(
                    len(projector.pending),
                    len(QWEN_XML.value_close + TOOL_CALL_CLOSE),
                )
        self.assertEqual(
            streamed_arguments(projected),
            json.dumps({"items": items}, separators=(",", ":")),
        )

    def test_text_held_for_a_tag_stays_short(self):
        # Text that may still complete a tag is held back and read again by
        # every put. Space in a tag and names are bounded, so degenerate
        # output holds little and is read in linear time.
        close = "\n</parameter>\n</function>\n</tool_call>"
        cases = (
            # A "<" in a value and then space, which may still end the value.
            (
                "<tool_call>\n<function=weather>\n<parameter=city>\nx <",
                " ",
                [("weather", {"city": "x <" + " " * 16384})],
            ),
            # A parameter's name that does not close.
            (
                "<tool_call>\n<function=weather>\n<parameter=c",
                "y",
                [("weather", {})],
            ),
            # A function's name that does not close.
            ("<tool_call>\n<function=w", "e", []),
            # Between parameters, a "<" that no ">" follows.
            ("<tool_call>\n<function=weather>\n<", "z", [("weather", {})]),
        )
        for head, filler, calls in cases:
            with self.subTest(head=head):
                projector = model_output.StreamingToolCallProjector(
                    weather_policy(), "held", syntax=QWEN_XML
                )
                projector.put(head)
                for _ in range(4096):
                    projector.put(filler * 4)
                    self.assertLess(len(projector.pending), 2 * MAX_NAME_LENGTH)
                projector.put(">\n" + close if filler != " " else close)
                _, read, _ = projector.finish(False)
                self.assertEqual(
                    [
                        (
                            call["function"]["name"],
                            json.loads(call["function"]["arguments"]),
                        )
                        for call in read
                    ],
                    calls,
                )

    def test_a_call_keeps_arguments_its_schema_does_not_allow(self):
        # A call is not checked against its tool's schema.
        schema = {
            **SCHEMA,
            "properties": {"city": {"type": "string", "enum": ["Berlin"]}},
        }
        policy = ToolPolicy(
            schemas={"weather": schema},
            required=False,
            parallel=True,
            strict=frozenset(),
            constrained=False,
        )
        projector = model_output.StreamingToolCallProjector(
            policy, "owned", syntax=QWEN_XML
        )
        projector.put(FakeTokenizer().fragments[5])
        _, calls, _ = projector.finish(False)
        self.assertEqual(calls[0]["function"]["arguments"], '{"city":"Paris"}')

    def test_split_tool_marker_omits_template_whitespace_and_parses_call(self):
        batches = [[17], [18]]
        harness = self.harness(Plan(batches), Plan(batches))
        tools = [{"type": "function", "function": {"name": "weather"}}]
        body = chat_body(tools=tools, reasoning_effort="none")
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            status, _, payload = harness.request("POST", "/v1/chat/completions", body)
            stream_status, _, stream_payload = harness.request(
                "POST", "/v1/chat/completions", dict(body, stream=True)
            )
        self.assertEqual((status, stream_status), (200, 200))
        content = json.loads(payload)["choices"][0]["message"]["content"]
        chunks = [
            json.loads(line[6:])
            for line in stream_payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]
        streamed = "".join(delta.get("content", "") for delta in deltas)
        self.assertIsNone(content)
        self.assertEqual(streamed, "")
        calls = next(delta["tool_calls"] for delta in deltas if "tool_calls" in delta)
        self.assertEqual(calls[0]["function"]["name"], "weather")
        self.assertNotIn("<tool_call>", stream_payload.decode())

    def test_chat_tool_stream_preserves_mixed_whitespace_exactly(self):
        batches = [[20], [21], [22], [23]]
        harness = self.harness(Plan(batches), Plan(batches))
        tools = [{"type": "function", "function": {"name": "weather"}}]
        body = chat_body(tools=tools, reasoning_effort="none")
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            status, _, payload = harness.request("POST", "/v1/chat/completions", body)
            stream_body = dict(body, stream=True)
            stream_status, _, stream_payload = harness.request(
                "POST", "/v1/chat/completions", stream_body
            )
        self.assertEqual((status, stream_status), (200, 200))
        message = json.loads(payload)["choices"][0]["message"]
        chunks = [
            json.loads(line[6:])
            for line in stream_payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]
        streamed = "".join(delta.get("content", "") for delta in deltas)
        expected = " \nalpha \t\n beta \t\n"
        self.assertEqual(message["content"], expected)
        self.assertEqual(streamed, message["content"])
        self.assertEqual(
            [
                call["function"]["name"]
                for delta in deltas
                for call in delta.get("tool_calls", [])
                if "name" in call["function"]
            ],
            ["weather"],
        )
        self.assertNotIn("<tool_call>", stream_payload.decode())

    def test_responses_tool_stream_preserves_mixed_whitespace_exactly(self):
        batches = [[20], [21], [22], [23]]
        harness = self.harness(Plan(batches), Plan(batches))
        tools = [{"type": "function", "name": "weather"}]
        body = responses_body(
            tools=tools,
            reasoning={"effort": "none"},
        )
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            status, _, payload = harness.request("POST", "/v1/responses", body)
            stream_status, _, stream_payload = harness.request(
                "POST", "/v1/responses", dict(body, stream=True)
            )
        self.assertEqual((status, stream_status), (200, 200))
        events = response_events(stream_payload)
        streamed = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.output_text.delta"
        )
        expected = " \nalpha \t\n beta \t\n"
        self.assertEqual(streamed, expected)
        for output in (json.loads(payload)["output"], events[-1]["response"]["output"]):
            self.assertEqual(
                [item["type"] for item in output],
                ["message", "function_call", "message"],
            )
            self.assertEqual(
                "".join(
                    item["content"][0]["text"]
                    for item in output
                    if item["type"] == "message"
                ),
                expected,
            )
        self.assertNotIn("<tool_call>", stream_payload.decode())

    def test_incomplete_tool_prefix_preserves_whitespace_without_xml(self):
        plans = [Plan([[20], [19]], reason="length") for _ in range(4)]
        harness = self.harness(*plans)
        chat_tools = [{"type": "function", "function": {"name": "weather"}}]
        responses_tools = [{"type": "function", "name": "weather"}]
        chat_request = chat_body(tools=chat_tools, reasoning_effort="none")
        responses_request = responses_body(
            tools=responses_tools, reasoning={"effort": "none"}
        )
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_request
            )
            stream_status, _, stream_payload = harness.request(
                "POST", "/v1/chat/completions", dict(chat_request, stream=True)
            )
            responses_status, _, responses_payload = harness.request(
                "POST", "/v1/responses", responses_request
            )
            responses_stream_status, _, responses_stream_payload = harness.request(
                "POST", "/v1/responses", dict(responses_request, stream=True)
            )
        self.assertEqual(
            (status, stream_status, responses_status, responses_stream_status),
            (200, 200, 200, 200),
        )
        expected = " \nalpha \t"
        chat_message = json.loads(payload)["choices"][0]["message"]
        chunks = [
            json.loads(line[6:])
            for line in stream_payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        chat_streamed = "".join(
            chunk["choices"][0]["delta"].get("content", "")
            for chunk in chunks
            if chunk["choices"]
        )
        self.assertEqual(chat_message["content"], expected)
        self.assertEqual(chat_streamed, expected)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")

        response = json.loads(responses_payload)
        response_message = next(
            item for item in response["output"] if item["type"] == "message"
        )
        events = response_events(responses_stream_payload)
        responses_streamed = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.output_text.delta"
        )
        completed_message = next(
            item
            for item in events[-1]["response"]["output"]
            if item["type"] == "message"
        )
        self.assertEqual(response_message["content"][0]["text"], expected)
        self.assertEqual(completed_message["content"][0]["text"], expected)
        self.assertEqual(responses_streamed, expected)
        for wire in (stream_payload, responses_stream_payload):
            self.assertNotIn(b"<tool_ca", wire)

    def test_incomplete_full_tool_marker_preserves_literal_prefix_exactly(self):
        plans = [Plan([[24]], reason="length") for _ in range(4)]
        harness = self.harness(*plans)
        chat_request = chat_body(
            tools=[{"type": "function", "function": {"name": "weather"}}],
            reasoning_effort="none",
        )
        responses_request = responses_body(
            tools=[{"type": "function", "name": "weather"}],
            reasoning={"effort": "none"},
        )
        with mock.patch.object(
            backend_api, "CallbackStreamer", SeededRandomChunkStreamer
        ):
            chat_status, _, chat_payload = harness.request(
                "POST", "/v1/chat/completions", chat_request
            )
            chat_stream_status, _, chat_stream_payload = harness.request(
                "POST", "/v1/chat/completions", dict(chat_request, stream=True)
            )
            responses_status, _, responses_payload = harness.request(
                "POST", "/v1/responses", responses_request
            )
            responses_stream_status, _, responses_stream_payload = harness.request(
                "POST", "/v1/responses", dict(responses_request, stream=True)
            )
        self.assertEqual(
            (
                chat_status,
                chat_stream_status,
                responses_status,
                responses_stream_status,
            ),
            (200, 200, 200, 200),
        )

        expected = "answer <"
        chat_message = json.loads(chat_payload)["choices"][0]["message"]
        chat_chunks = [
            json.loads(line[6:])
            for line in chat_stream_payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        chat_streamed = "".join(
            chunk["choices"][0]["delta"].get("content", "")
            for chunk in chat_chunks
            if chunk["choices"]
        )
        self.assertEqual(chat_message["content"], expected)
        # The call the limit cut is no call.
        self.assertNotIn("tool_calls", chat_message)
        self.assertEqual(chat_streamed, expected)
        self.assertEqual(chat_chunks[-1]["choices"][0]["finish_reason"], "length")

        response = json.loads(responses_payload)
        self.assertEqual(response["status"], "incomplete")
        self.assertEqual([item["type"] for item in response["output"]], ["message"])
        nonstream_text = response["output"][0]["content"][0]["text"]
        events = response_events(responses_stream_payload)
        streamed_text = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.output_text.delta"
        )
        completed = events[-1]["response"]
        self.assertEqual(completed["status"], "incomplete")
        # The stream sent the call's start, and ends it incomplete.
        self.assertEqual(
            [(item["type"], item["status"]) for item in completed["output"]],
            [("message", "completed"), ("function_call", "incomplete")],
        )
        completed_text = completed["output"][0]["content"][0]["text"]
        self.assertEqual(nonstream_text, expected)
        self.assertEqual(streamed_text, expected)
        self.assertEqual(completed_text, expected)
        for wire in (chat_stream_payload, responses_stream_payload):
            self.assertNotIn(b"<tool_call>", wire)

    def test_arguments_that_are_not_an_object_stay_history_text(self):
        # A tool call the client's output limit cut, or that the model wrote
        # wrong, comes back as history. The model must see the text it
        # produced; refusing the request would leave the agent unable to
        # continue at all.
        def history_arguments(arguments):
            messages = chat_messages.normalize_messages(
                [
                    {"role": "user", "content": "save it"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "shell", "arguments": arguments},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "failed"},
                    {"role": "user", "content": "continue"},
                ],
                vision=True,
            )
            return messages[1]["tool_calls"][0]["function"]["arguments"]

        truncated = '{"command": "cat <<EOF > archive/batch4.jsonl\\n{\\"id\\": 1'
        for arguments, expected in (
            (truncated, truncated),
            ('{"x": 1,}', '{"x": 1,}'),
            ('{"x": NaN}', '{"x": NaN}'),
            ("not json", "not json"),
            ('"abc"', '"abc"'),
            ("[1]", "[1]"),
            ("5", "5"),
            (["list"], '["list"]'),
            # Some providers send a call without arguments as "".
            ('{"a": 1}', {"a": 1}),
            ({"a": 1}, {"a": 1}),
            ("", {}),
            (" \n", {}),
            (None, {}),
        ):
            with self.subTest(arguments=arguments):
                self.assertEqual(history_arguments(arguments), expected)
        rendered = chat_messages.template_messages(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "shell", "arguments": "[1]"},
                        }
                    ],
                }
            ]
        )
        self.assertEqual(
            rendered,
            [
                {
                    "role": "assistant",
                    "content": 'Incomplete tool call:\n{"name": "shell", "arguments": "[1]"}',
                }
            ],
        )


class TextAfterToolCallTests(unittest.TestCase):
    # Text around calls: the output in #231, text between calls, a preface
    # to parallel calls, a tool-only turn, text with whitespace at its
    # edges, and markup-like text after a call.
    OUTPUTS = [
        "First message. "
        + weather_call("Paris")
        + "POST-CALL TEXT THAT SHOULD BE VISIBLE",
        "Text. "
        + weather_call("Paris")
        + "\nMore text.\n"
        + weather_call("Rome")
        + "\nEnd.",
        "I'll check both.\n\n" + weather_call("Paris") + "\n" + weather_call("Rome"),
        weather_call("Paris") + "\n" + weather_call("Rome") + "\n",
        " \nalpha \t" + weather_call("Paris") + "\n beta \t\n",
        "answer <" + weather_call("Paris") + "<b> & </tool_ok>",
    ]
    # Outputs with their content and their runs of text and calls. The
    # template's whitespace around calls, before the first text or after the
    # last, is neither streamed nor reported, at a normal finish or a cut.
    # Between two texts it is their separator and streams with the later
    # one, and text keeps its own whitespace.
    WHITESPACE = [
        (
            "Text. " + PARIS + "\nMore text.\n" + ROME + "\n",
            "Text. \nMore text.\n",
            [
                ("text", "Text. "),
                ("call", "weather"),
                ("text", "\nMore text.\n"),
                ("call", "weather"),
            ],
        ),
        (
            "I'll check both.\n\n" + PARIS + "\n" + ROME + "\n",
            "I'll check both.\n\n",
            [
                ("text", "I'll check both.\n\n"),
                ("call", "weather"),
                ("call", "weather"),
            ],
        ),
        (
            " \n" + PARIS + "\n" + ROME + "\nDone.",
            "\nDone.",
            [("call", "weather"), ("call", "weather"), ("text", "\nDone.")],
        ),
        (
            "Checking both." + PARIS + "\n" + ROME + "Done.",
            "Checking both.\nDone.",
            [
                ("text", "Checking both."),
                ("call", "weather"),
                ("call", "weather"),
                ("text", "\nDone."),
            ],
        ),
        (
            "Hi" + PARIS + "\n" + ROME + "\nBye",
            "Hi\n\nBye",
            [
                ("text", "Hi"),
                ("call", "weather"),
                ("call", "weather"),
                ("text", "\n\nBye"),
            ],
        ),
        (PARIS + "\n" + ROME + "\n", "", [("call", "weather")] * 2),
    ]

    def test_text_after_a_call_streams_and_survives_a_cut(self):
        # The reproduction in #231.
        policy = normalize_tools(
            [
                {
                    "type": "function",
                    "function": {"name": "read", "parameters": {"type": "object"}},
                }
            ],
            "auto",
            True,
        )[1]
        projector = model_output.StreamingToolCallProjector(policy, 1, syntax=QWEN_XML)
        call = "<tool_call>\n<function=read>\n</function>\n</tool_call>"
        first = projector.put("First message. " + call)
        second = projector.put("POST-CALL TEXT THAT SHOULD BE VISIBLE")
        # The call streams whole once it closes: its header, then its
        # arguments.
        self.assertEqual([kind for kind, _ in first], ["content", "tool", "tool"])
        self.assertEqual(second, [("content", "POST-CALL TEXT THAT SHOULD BE VISIBLE")])
        content, calls, owed = projector.finish(True)
        self.assertEqual(
            content, "First message. POST-CALL TEXT THAT SHOULD BE VISIBLE"
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(owed, [])

    def test_a_cut_reports_the_text_it_streamed_without_markup(self):
        for text in self.OUTPUTS:
            for end in range(len(text) + 1):
                cut = text[:end]
                results = set()
                for size in (1, 3, 17, None):
                    content, calls, projected = project(
                        cut, weather_policy(), incomplete=True, size=size
                    )
                    with self.subTest(cut=cut, size=size):
                        self.assertEqual(streamed_text(projected), content)
                        self.assertNotIn("<tool_call", content)
                        self.assertNotIn("</function", content)
                        # No text the model wrote outside a call is lost.
                        self.assertEqual(
                            re.sub(r"\s", "", content), visible_outside_calls(cut)
                        )
                    results.add((content, json.dumps(calls)))
                with self.subTest(cut=cut):
                    self.assertEqual(len(results), 1, results)

    def test_a_completed_output_streams_its_content(self):
        for text, content in zip(
            self.OUTPUTS,
            [
                "First message. POST-CALL TEXT THAT SHOULD BE VISIBLE",
                "Text. \nMore text.\n\nEnd.",
                "I'll check both.\n\n",
                "",
                " \nalpha \t\n beta \t\n",
                "answer <<b> & </tool_ok>",
            ],
            strict=True,
        ):
            for size in (1, 3, 17, None):
                with self.subTest(text=text, size=size):
                    reported, _, projected = project(text, weather_policy(), size=size)
                    self.assertEqual(reported, content)
                    self.assertEqual(streamed_text(projected), content)

    def test_whitespace_alone_is_text_only_between_texts(self):
        for text, content, runs in self.WHITESPACE:
            for incomplete in (False, True):
                for size in (1, 3, None):
                    with self.subTest(text=text, incomplete=incomplete, size=size):
                        reported, _, projected = project(
                            text, weather_policy(), incomplete=incomplete, size=size
                        )
                        self.assertEqual(text_runs(projected), runs)
                        self.assertEqual(reported, content)

    def test_non_streaming_tool_output_uses_the_streaming_projector(self):
        def joined(items):
            text = "".join(value for kind, value in items if kind == "text")
            return text, [value for kind, value in items if kind == "call"]

        for text, _, _ in self.WHITESPACE:
            outputs = []
            for stream in (False, True):
                with self.subTest(text=text, stream=stream):
                    status, payload = respond(
                        "/v1/chat/completions", text, stream, False
                    )
                    self.assertEqual(status, 200, payload)
                    outputs.append(joined(chat_output(payload, stream)[0]))
            with self.subTest(text=text):
                self.assertEqual(outputs[0], outputs[1])
        # A call without its required argument comes back as the model wrote
        # it, and so does the text after it.
        text = "<tool_call>\n<function=weather>\n</function>\n</tool_call>Done."
        status, payload = respond("/v1/chat/completions", text, False, False)
        self.assertEqual(status, 200, payload)
        message = json.loads(payload)["choices"][0]["message"]
        self.assertEqual(message["content"], "Done.")
        self.assertEqual(message["tool_calls"][0]["function"]["arguments"], "{}")

    def test_whitespace_around_parallel_calls_in_every_protocol(self):
        # After a preface and parallel calls, the newlines between and after
        # the calls are not text. With text after the calls as well, the
        # newline between them separates the two texts. Only a complete chat
        # message joins its text ahead of its calls.
        paris, rome = weather_call("Paris"), weather_call("Rome")
        calls = [("call", '{"city":"Paris"}'), ("call", '{"city":"Rome"}')]
        for text, joined, ordered in (
            (
                "I'll check both.\n\n" + paris + "\n" + rome + "\n",
                [("text", "I'll check both.\n\n")] + calls,
                [("text", "I'll check both.\n\n")] + calls,
            ),
            (
                "Checking both." + paris + "\n" + rome + "Done.",
                [("text", "Checking both.\nDone.")] + calls,
                [("text", "Checking both.")] + calls + [("text", "\nDone.")],
            ),
        ):
            for path, output in (
                ("/v1/chat/completions", chat_output),
                ("/v1/responses", responses_output),
                ("/v1/messages", messages_output),
            ):
                for stream in (False, True):
                    with self.subTest(text=text, path=path, stream=stream):
                        status, payload = respond(path, text, stream, False)
                        self.assertEqual(status, 200, payload)
                        items, _ = output(payload, stream)
                        chat = path == "/v1/chat/completions" and not stream
                        self.assertEqual(items, joined if chat else ordered)

    def check_cut_after_text_following_a_call(self, path, output, complete, finish):
        # The model writes text, a call and more text, and the token limit
        # cuts a second call inside its argument: a stream ends it with the
        # arguments it sent, a complete response leaves it out.
        text = (
            "First message. "
            + weather_call("Paris")
            + "\nPost-call text.\n"
            + "<tool_call>\n<function=weather>\n<parameter=city>\nRo"
        )
        streamed = [
            ("text", "First message. "),
            ("call", '{"city":"Paris"}'),
            ("text", "\nPost-call text.\n"),
            ("call", '{"city":"Ro'),
        ]
        for stream in (False, True):
            for thinking in (False, True):
                with self.subTest(stream=stream, thinking=thinking):
                    reasoning = "Reasoning.</think>" if thinking else ""
                    status, payload = respond(
                        path, reasoning + text, stream, thinking, "length"
                    )
                    self.assertEqual(status, 200, payload)
                    self.assertNotIn(b"<tool_call", payload)
                    items = [("reasoning", "Reasoning.")] if thinking else []
                    items += streamed if stream else complete
                    self.assertEqual(output(payload, stream), (items, finish))

    def test_chat_keeps_text_after_a_call_at_length(self):
        self.check_cut_after_text_following_a_call(
            "/v1/chat/completions",
            chat_output,
            [
                ("text", "First message. \nPost-call text.\n"),
                ("call", '{"city":"Paris"}'),
            ],
            "length",
        )

    def test_responses_keep_text_after_a_call_at_length(self):
        self.check_cut_after_text_following_a_call(
            "/v1/responses",
            responses_output,
            [
                ("text", "First message. "),
                ("call", '{"city":"Paris"}'),
                ("text", "\nPost-call text.\n"),
            ],
            "incomplete",
        )

    def test_messages_keep_text_after_a_call_at_max_tokens(self):
        self.check_cut_after_text_following_a_call(
            "/v1/messages",
            messages_output,
            [
                ("text", "First message. "),
                ("call", '{"city":"Paris"}'),
                ("text", "\nPost-call text.\n"),
            ],
            "max_tokens",
        )

    def test_responses_stored_object_matches_what_each_mode_sent(self):
        # Items closed before the cut are complete in both modes. The call
        # the token limit cut is none in a complete response; a stream, which
        # sent its start, stores it incomplete.
        text = (
            "First message. "
            + PARIS
            + "\nPost-call text.\n"
            + "<tool_call>\n<function=weather>\n<parameter=city>\nRo"
        )
        stored = []
        for stream in (False, True):
            harness = character_harness(text, "length")
            try:
                status, _, payload = harness.request(
                    "POST",
                    "/v1/responses",
                    weather_request("/v1/responses", stream, False),
                )
                self.assertEqual(status, 200, payload)
                response = (
                    events(payload)[-1]["response"] if stream else json.loads(payload)
                )
                status, _, payload = harness.request(
                    "GET", "/v1/responses/" + response["id"]
                )
                self.assertEqual(status, 200, payload)
            finally:
                harness.close()
            public_id = response["id"].removeprefix("resp_")
            stored.append(
                json.loads(payload.decode().replace(public_id, "id"))["output"]
            )
        self.assertEqual(stored[1][:3], stored[0])
        self.assertEqual(
            [(item["type"], item["status"]) for item in stored[1]],
            [
                ("message", "completed"),
                ("function_call", "completed"),
                ("message", "completed"),
                ("function_call", "incomplete"),
            ],
        )

    def test_thinking_only_output_ends_with_an_empty_text_block_in_both_modes(self):
        for path, output in (
            ("/v1/responses", responses_output),
            ("/v1/messages", messages_output),
        ):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    status, payload = respond(path, "Reasoning.</think>", stream, True)
                    self.assertEqual(status, 200, payload)
                    self.assertEqual(
                        output(payload, stream)[0],
                        [("reasoning", "Reasoning."), ("text", "")],
                    )
