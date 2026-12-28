import json
import random
import unittest
from itertools import product
from unittest import mock

from dev.tests.server_fixtures import (
    FakeRuntime,
    FakeTokenizer,
    Harness,
    PassthroughStreamer,
    Plan,
    byte_backend,
    chat_body,
    function_tool,
    response_events,
    responses_body,
    tool_call,
)
from dev.tests.tool_output import (
    Reader,
    read_output,
    streamed_arguments,
    streamed_text,
)
from server import backend as backend_api
from server import chat_messages
from server.chat_format import (
    QWEN_XML,
    TOOL_CALL_CLOSE,
)
from server.dialects import responses
from server.tool_schema import (
    MAX_NAME_LENGTH,
    ToolPolicy,
)

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
TOOL = function_tool("weather", parameters=SCHEMA)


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
    """A tokenizer of `text`'s characters, or a list's pieces, and the token of each."""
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
    """The answer to a request whose model writes `text`, `size` characters a token."""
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
    """A chat's reasoning, text, call arguments and finish reason, in stream order."""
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
    """A response's reasoning, text, call arguments and status, in output order."""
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
    """A message's thinking, text, tool input and stop reason, in block order."""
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


# An opening that names no function, as its name holds a line break.
NO_CALL = "<tool_call>\n<function=a\nb>\n</function>\n</tool_call>"
QUOTED = "<tool_call>\n<function=name>"


class ReasoningAroundCallsTests(unittest.TestCase):
    """Text after a call in an open think block is reasoning until the block closes."""

    # Outputs that start in the reasoning, and their runs, a call by its city.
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
        # A block that never closes keeps its text, as reasoning, beside its calls.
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
        # The newlines after a close go, but for those after another call.
        (
            f"{PARIS}</think>\n\nMild.",
            [("call", "Paris"), ("text", "Mild.")],
        ),
        (
            f"{PARIS}</think>\n\n{ROME}\nMild.",
            [("call", "Paris"), ("call", "Rome"), ("text", "\nMild.")],
        ),
        # After a closed block, text is the answer's, and a later close is dropped.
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
        # Newlines alone go after a close, and none after a later one.
        (
            "Plan.</think>\n \n\tMild.\n</think>\nWarm.",
            [("reasoning", "Plan."), ("text", " \n\tMild.\n\nWarm.")],
        ),
        # An opening that names no function, or never closes, is reasoning.
        (
            f"Plan.{QUOTED}, then arguments.</think>Mild.",
            [("reasoning", f"Plan.{QUOTED}, then arguments."), ("text", "Mild.")],
        ),
        (
            f"Plan.{QUOTED} so: {PARIS}Now Rome.",
            [
                ("reasoning", f"Plan.{QUOTED} so: "),
                ("call", "Paris"),
                ("reasoning", "Now Rome."),
            ],
        ),
        (
            f"Plan.{NO_CALL}Mild.</think>Warm.",
            [("reasoning", f"Plan.{NO_CALL}Mild."), ("text", "Warm.")],
        ),
        (
            f"Plan.{PARIS}Now Rome.{NO_CALL}Mild.</think>",
            [
                ("reasoning", "Plan."),
                ("call", "Paris"),
                ("reasoning", f"Now Rome.{NO_CALL}Mild."),
            ],
        ),
    )

    @staticmethod
    def read(text, cuts, incomplete=False):
        """The runs `text` reads as, arriving in pieces that end at `cuts`."""
        reader = Reader(weather_policy(), streaming=True, thinking=True)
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
            take(reader.put(text[start:end]))
        content, calls, owed = reader.finish(incomplete)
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
                                # One message: its reasoning, its text, its calls.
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
        text = f"Plan.{PARIS}\nNow Rome.\n"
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

    def test_a_cut_after_a_quoted_opening_keeps_the_reasoning(self):
        text = f"Plan.{QUOTED} and more"
        runs, content, calls = self.read(text, range(1, len(text)), incomplete=True)
        self.assertEqual((runs, content, calls), ([("reasoning", text)], "", 0))

    def test_whitespace_after_a_call_is_held_in_pieces(self):
        # Joined by every put, held whitespace would cost its length squared.
        reader = Reader(weather_policy(), thinking=True)
        reader.put(PARIS)
        for _ in range(64):
            self.assertEqual(reader.put("\n"), [])
        self.assertEqual(reader.reasoning_space, ["\n"] * 64)
        self.assertEqual(
            reader.put("Rome."), [("reasoning_content", "\n" * 64 + "Rome.")]
        )

    def test_the_next_turn_renders_it_in_its_think_block(self):
        # Sent back, the items are one assistant turn.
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
    def harness(self, *plans):
        value = Harness(FakeRuntime(*plans))
        self.addCleanup(value.close)
        return value

    def test_a_call_interrupts_the_reasoning_where_a_call_may_follow(self):
        # Elsewhere the tag is reasoning text.
        text = "why<tool_call>\n<function=weather>\n</function>\n</tool_call>"
        for policy, expected in ((weather_policy(), ("why", 1)), (None, (text, 0))):
            for size in range(1, len(text) + 1):
                with self.subTest(tools=policy is not None, size=size):
                    reasoning, _, calls, _ = Reader(policy, thinking=True).read(
                        text[at : at + size] for at in range(0, len(text), size)
                    )
                    self.assertEqual((reasoning, len(calls)), expected)

    def test_a_think_end_after_a_call_is_dropped_in_any_protocol(self):
        # A </think> after the reasoning's is dropped outside a call.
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
                # A stream ends it incomplete; a complete response leaves it out.
                self.assertEqual(
                    calls, [("incomplete", '{"city":"Par')] if stream else []
                )
                raw = harness.post(
                    "/v1/responses",
                    {
                        "model": "test-model",
                        "previous_response_id": response["id"],
                        "input": "Continue.",
                        "reasoning": {"effort": "none"},
                        "max_output_tokens": 16,
                    },
                )
                self.assertEqual(raw["status"], "completed")
                stored = harness.get("/v1/responses/" + response["id"])
                self.assertEqual(stored["output"], response["output"])

    def test_complete_and_partial_calls_survive_arbitrary_chunk_boundaries(self):
        tokenizer = FakeTokenizer()
        text = tokenizer.fragments[5] + tokenizer.fragments[13]
        policy = weather_policy()
        expected = None
        for size in (1, 3, 17, len(text)):
            result = read_output(text, policy, "owned", incomplete=True, size=size)[:2]
            if expected is None:
                expected = result
            self.assertEqual(result, expected)
        self.assertEqual(
            [call["function"]["arguments"] for call in expected[1]],
            ['{"city":"Paris"}'],
        )

    def test_typed_parameter_value_keeps_pending_bounded(self):
        # Rescanned by every put, a JSON value would cost its length squared.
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
        reader = Reader(policy, "typed", syntax=QWEN_XML)
        projected = []
        for offset in range(0, len(text), 4):
            projected += reader.put(text[offset : offset + 4])
            if reader.state == "value":
                # No longer than the longest end of a value.
                self.assertLess(
                    len(reader.pending),
                    len(QWEN_XML.value_close + TOOL_CALL_CLOSE),
                )
        self.assertEqual(
            streamed_arguments(projected),
            json.dumps({"items": items}, separators=(",", ":")),
        )

    def test_text_held_for_a_tag_stays_short(self):
        # Every put reads the held text again.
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
                reader = Reader(weather_policy(), "held", syntax=QWEN_XML)
                reader.put(head)
                for _ in range(4096):
                    reader.put(filler * 4)
                    self.assertLess(len(reader.pending), 2 * MAX_NAME_LENGTH)
                reader.put(">\n" + close if filler != " " else close)
                _, read, _ = reader.finish(False)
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
        reader = Reader(policy, "owned", syntax=QWEN_XML)
        reader.put(FakeTokenizer().fragments[5])
        _, calls, _ = reader.finish(False)
        self.assertEqual(calls[0]["function"]["arguments"], '{"city":"Paris"}')

    def test_chat_tool_stream_preserves_mixed_whitespace_exactly(self):
        batches = [[20], [21], [22], [23]]
        harness = self.harness(Plan(batches), Plan(batches))
        tools = [function_tool("weather")]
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

    def test_incomplete_full_tool_marker_preserves_literal_prefix_exactly(self):
        plans = [Plan([[24]], reason="length") for _ in range(4)]
        harness = self.harness(*plans)
        chat_request = chat_body(
            tools=[function_tool("weather")],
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
        # The model must see the text it produced; a refusal would stop the agent.
        def history_arguments(arguments):
            messages = chat_messages.normalize_messages(
                [
                    {"role": "user", "content": "save it"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tool_call("shell", arguments, "call_1")],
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
    # The template's whitespace around calls is dropped, except between two texts.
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

    def test_whitespace_alone_is_text_only_between_texts(self):
        for text, content, expected in self.WHITESPACE:
            for incomplete, size in product((False, True), (1, 3, None)):
                with self.subTest(text=text, incomplete=incomplete, size=size):
                    reported, _, projected = read_output(
                        text, weather_policy(), incomplete=incomplete, size=size
                    )
                    runs = []
                    for kind, value in projected:
                        if kind == "content":
                            append_run(runs, "text", value)
                        elif "name" in value["function"]:
                            runs.append(("call", value["function"]["name"]))
                    self.assertEqual((reported, runs), (content, expected))

    def test_the_limit_drops_a_tag_it_cut_and_an_answer_keeps_its_end(self):
        for incomplete, expected in ((False, "Done.</thi"), (True, "Done.")):
            for policy in (None, weather_policy()):
                content, _, projected = read_output(
                    "Done.</thi", policy, incomplete=incomplete, size=1
                )
                self.assertEqual(
                    (content, streamed_text(projected)), (expected, expected)
                )

    def check_cut_after_text_following_a_call(self, path, output, complete, finish):
        # A second call is cut inside its argument.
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
        # A stream stores the cut call as incomplete.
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
