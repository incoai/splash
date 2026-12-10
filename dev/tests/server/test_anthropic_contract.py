import copy
import json
import unittest
from contextlib import nullcontext
from unittest import mock

from dev.tests.server_fixtures import (
    FOREVER,
    FakeConstraintFactory,
    FakeRuntime,
    FakeTokenizer,
    HarnessTestCase,
    ImagePadTokenizer,
    Plan,
    TemplateTokenizer,
    anthropic_body,
    document_block,
    make_frontend,
    no_signed_thinking,
    png_data_url,
    reasoning_template,
    response_events,
    serve_context,
)
from server import documents, web_search
from server import frontend as request_frontend
from server.chat_messages import normalize_messages
from server.dialects import anthropic as anthropic_dialect
from server.errors import APIError
from server.output import MAX_STOP_CHARACTERS
from server.tool_schema import normalize_tools

SCHEMA = {
    "type": "object",
    "properties": {"x": {"type": "integer"}},
    "required": ["x"],
    "additionalProperties": False,
}
FORMAT = {"type": "json_schema", "schema": SCHEMA}


def request_body(**fields):
    return {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16,
        **fields,
    }


def tool_search_body(content, **fields):
    return request_body(
        messages=[
            {"role": "user", "content": "Check Paris."},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_search",
                        "name": "ToolSearch",
                        "input": {"query": "select:weather"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_search",
                        "content": content,
                    }
                ],
            },
        ],
        tools=[
            {"name": "ToolSearch", "input_schema": {"type": "object"}},
            {
                "name": "weather",
                "description": "Get the weather for a city.",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
                "defer_loading": True,
            },
            {"name": "time", "input_schema": {"type": "object"}},
        ],
        **fields,
    )


WEATHER = {
    "name": "weather",
    "description": "Get the weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}
TIME = {"name": "time", "input_schema": {"type": "object"}}


def tool_addition(definition):
    """A system message's block defining a tool that became available."""
    return {
        "type": "tool_addition",
        "tool": {"type": "tool_definition", "definition": copy.deepcopy(definition)},
    }


def tool_by_name(kind, name):
    """A system message's tool_addition or tool_removal block naming a tool."""
    return {"type": kind, "tool": {"type": "tool_reference", "name": name}}


def stream_events(payload):
    return [
        json.loads(line.removeprefix("data: "))
        for line in payload.decode().splitlines()
        if line.startswith("data: ")
    ]


class AnthropicAdapterTest(unittest.TestCase):
    def test_billing_only_system_suffix_does_not_hide_an_assistant_prefill(self):
        body = request_body(
            messages=[
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "unfinished answer"},
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "x-anthropic-billing-header: accounting",
                        }
                    ],
                },
            ]
        )
        counted = anthropic_dialect.to_chat_prompt(
            body, thinking_resolver=no_signed_thinking
        )
        self.assertEqual(counted["messages"][-1]["role"], "assistant")
        with self.assertRaisesRegex(APIError, "final assistant message"):
            anthropic_dialect.to_chat_body(body, thinking_resolver=no_signed_thinking)

    def test_tool_references_preserve_text_order_and_error_status(self):
        for is_error in (False, True):
            with self.subTest(is_error=is_error):
                body = tool_search_body(
                    [
                        {"type": "text", "text": "Found:"},
                        {"type": "tool_reference", "tool_name": "weather"},
                        {"type": "text", "text": "Also:"},
                        {"type": "tool_reference", "tool_name": "time"},
                    ]
                )
                body["messages"][-1]["content"][0]["is_error"] = is_error
                original = copy.deepcopy(body)
                chat = anthropic_dialect.to_chat_prompt(
                    body, thinking_resolver=no_signed_thinking
                )
                expected = [
                    {"type": "text", "text": text}
                    for text in (
                        "Found:",
                        "\nAvailable tool: weather\n",
                        "Also:",
                        "\nAvailable tool: time\n",
                    )
                ]
                if is_error:
                    failed = {"type": "text", "text": "Tool execution failed:\n"}
                    expected = [failed, *expected]
                self.assertEqual(
                    chat["messages"][-1],
                    {
                        "role": "tool",
                        "tool_call_id": "toolu_search",
                        "content": expected,
                    },
                )
                self.assertEqual(body, original)

    def test_tool_references_preserve_image_positions(self):
        url = png_data_url()
        body = tool_search_body(
            [
                {"type": "tool_reference", "tool_name": "weather"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": url.split(",", 1)[1],
                    },
                },
                {"type": "tool_reference", "tool_name": "time"},
            ]
        )
        chat = anthropic_dialect.to_chat_prompt(
            body, thinking_resolver=no_signed_thinking
        )
        self.assertEqual(
            chat["messages"][-1]["content"],
            [
                {"type": "text", "text": "\nAvailable tool: weather\n"},
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "\nAvailable tool: time\n"},
            ],
        )

    def test_tool_reference_without_tools_preserves_name(self):
        name = "mcp__hindsight__recall"
        body = tool_search_body([{"type": "tool_reference", "tool_name": name}])
        del body["tools"]
        chat = anthropic_dialect.to_chat_prompt(
            body, thinking_resolver=no_signed_thinking
        )
        self.assertEqual(chat["messages"][-1]["content"], f"\nAvailable tool: {name}\n")

    def test_tool_references_name_tools_by_the_tool_name_rule(self):
        for name in ("mcp.search", "web search", "x" * 256):
            with self.subTest(name=name):
                chat = anthropic_dialect.to_chat_prompt(
                    tool_search_body([{"type": "tool_reference", "tool_name": name}]),
                    thinking_resolver=no_signed_thinking,
                )
                self.assertIn(f"Available tool: {name}", str(chat["messages"]))
        for name in (
            None,
            "",
            7,
            [],
            " lead",
            "bad\nname",
            "a>b",
            "x" * 257,
            "e\u0301",
        ):
            with self.subTest(name=name), self.assertRaises(APIError) as caught:
                anthropic_dialect.to_chat_prompt(
                    tool_search_body([{"type": "tool_reference", "tool_name": name}]),
                    thinking_resolver=no_signed_thinking,
                )
            self.assertEqual(caught.exception.status, 400)
            self.assertIn("tool_reference.tool_name must be", caught.exception.message)

    def test_tool_references_are_only_supported_in_tool_results(self):
        for role in ("user", "assistant"):
            with self.subTest(role=role), self.assertRaises(APIError) as caught:
                anthropic_dialect.to_chat_prompt(
                    request_body(
                        messages=[
                            {
                                "role": role,
                                "content": [
                                    {"type": "tool_reference", "tool_name": "weather"}
                                ],
                            }
                        ]
                    ),
                    thinking_resolver=no_signed_thinking,
                )
            self.assertEqual(caught.exception.status, 400)

    def test_redacted_history_preserves_visible_text_and_tool_calls(self):
        body = request_body(
            messages=[
                {"role": "user", "content": "Check Paris."},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "opaque-provider-data"},
                        {"type": "text", "text": "Checking."},
                        {
                            "type": "tool_use",
                            "id": "call1",
                            "name": "weather",
                            "input": {"city": "Paris"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call1",
                            "content": "Sunny.",
                        }
                    ],
                },
            ]
        )
        original = copy.deepcopy(body)
        translated = anthropic_dialect.to_chat_prompt(
            body, thinking_resolver=no_signed_thinking
        )
        messages = translated["messages"]
        self.assertEqual(messages[1]["content"], "Checking.")
        self.assertNotIn("reasoning_content", messages[1])
        self.assertEqual(
            messages[1]["tool_calls"][0]["function"]["arguments"], {"city": "Paris"}
        )
        self.assertEqual(messages[2]["tool_call_id"], "call1")
        self.assertNotIn("opaque-provider-data", json.dumps(messages))
        self.assertEqual(body, original)

    def test_redacted_history_requires_assistant_and_nonempty_data(self):
        for role, data in (
            ("user", "opaque"),
            ("assistant", None),
            ("assistant", 7),
            ("assistant", ""),
        ):
            with (
                self.subTest(role=role, data=data),
                self.assertRaises(APIError) as caught,
            ):
                anthropic_dialect.to_chat_prompt(
                    request_body(
                        messages=[
                            {
                                "role": role,
                                "content": [
                                    {"type": "redacted_thinking", "data": data}
                                ],
                            }
                        ]
                    ),
                    thinking_resolver=no_signed_thinking,
                )
            self.assertEqual(caught.exception.status, 400)

    def test_empty_context_management_preserves_template_defaults(self):
        for fields in (
            {},
            {"context_management": None},
            {"context_management": {}},
            {"context_management": {"edits": []}},
        ):
            with self.subTest(fields=fields):
                self.assertNotIn(
                    "preserve_thinking",
                    anthropic_dialect.to_chat_prompt(
                        request_body(**fields), thinking_resolver=no_signed_thinking
                    ),
                )

    def test_format_aliases_preserve_schema_and_input(self):
        for fields in (
            {"output_config": {"format": FORMAT}},
            {"output_format": FORMAT},
        ):
            with self.subTest(fields=fields):
                body = request_body(**fields)
                original = copy.deepcopy(body)
                translated, _ = anthropic_dialect.to_chat_body(
                    body, thinking_resolver=no_signed_thinking
                )
                self.assertEqual(body, original)
                self.assertEqual(
                    translated["response_format"],
                    {
                        "type": "json_schema",
                        "json_schema": {"schema": SCHEMA, "strict": True},
                    },
                )
                self.assertEqual(translated["reasoning_effort"], "none")

    def test_format_and_effort_can_be_combined_with_tools(self):
        body = request_body(
            thinking={"type": "adaptive"},
            output_config={"effort": "xhigh", "format": FORMAT},
            tools=[{"name": "lookup", "input_schema": {"type": "object"}}],
        )
        translated = anthropic_dialect.to_chat_prompt(
            body, thinking_resolver=no_signed_thinking
        )
        self.assertEqual(translated["reasoning_effort"], "xhigh")
        self.assertEqual(translated["response_format"]["json_schema"]["schema"], SCHEMA)
        self.assertEqual(translated["tools"][0]["function"]["name"], "lookup")

    def test_a_strict_tool_stays_strict(self):
        body = request_body(
            tools=[
                {"name": "lookup", "input_schema": {"type": "object"}, "strict": True}
            ],
        )
        translated = anthropic_dialect.to_chat_prompt(
            body, thinking_resolver=no_signed_thinking
        )
        self.assertIs(translated["tools"][0]["function"]["strict"], True)

    def test_format_shape_validation_is_independent_of_thinking(self):
        invalid = [{"output_config": value} for value in ([], "json_schema", False)]
        invalid.extend(
            {"output_config": {"format": value}}
            for value in (
                [],
                {},
                {"type": "text"},
                {"type": "json_schema"},
                {"type": "json_schema", "schema": []},
            )
        )
        invalid.extend(
            {"output_format": value}
            for value in ([], {}, {"type": "json_schema", "schema": 1})
        )
        invalid.append({"output_config": {"format": FORMAT}, "output_format": FORMAT})
        for fields in invalid:
            for thinking in (
                None,
                {"type": "enabled", "budget_tokens": 1024},
                {"type": "adaptive"},
            ):
                with self.subTest(fields=fields, thinking=thinking):
                    with self.assertRaises(APIError):
                        anthropic_dialect.to_chat_prompt(
                            request_body(thinking=thinking, **fields),
                            thinking_resolver=no_signed_thinking,
                        )
        # A null format is one left out.
        for fields in (
            {"output_config": {"format": None}},
            {"output_config": {"format": None}, "output_format": FORMAT},
        ):
            with self.subTest(fields=fields):
                chat = anthropic_dialect.to_chat_prompt(
                    request_body(**fields), thinking_resolver=no_signed_thinking
                )
                self.assertEqual(
                    chat.get("response_format"),
                    None
                    if "output_format" not in fields
                    else {
                        "type": "json_schema",
                        "json_schema": {"schema": FORMAT["schema"], "strict": True},
                    },
                )

    def test_anthropic_tool_history_and_choice_use_one_chat_pipeline(self):
        translated, _ = anthropic_dialect.to_chat_body(
            anthropic_body(
                system=[{"type": "text", "text": "be exact"}],
                messages=[
                    {"role": "user", "content": "read it"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "read_file",
                                "input": {"path": "a.py"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [{"type": "text", "text": "contents"}],
                            },
                            {"type": "text", "text": "summarize"},
                        ],
                    },
                ],
                tools=[
                    {
                        "name": "read_file",
                        "description": "Read a local file",
                        "input_schema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    }
                ],
                tool_choice={
                    "type": "tool",
                    "name": "read_file",
                    "disable_parallel_tool_use": True,
                },
            ),
            thinking_resolver=no_signed_thinking,
        )
        self.assertEqual(
            translated["messages"][0], {"role": "system", "content": "be exact"}
        )
        self.assertEqual(translated["messages"][2]["tool_calls"][0]["id"], "toolu_1")
        self.assertEqual(translated["messages"][3]["role"], "tool")
        self.assertEqual(translated["messages"][4]["content"], "summarize")
        self.assertEqual(
            translated["tool_choice"],
            {"type": "function", "function": {"name": "read_file"}},
        )
        self.assertFalse(translated["parallel_tool_calls"])

    def test_anthropic_adaptive_thinking_maps_reasoning_effort(self):
        translated, _ = anthropic_dialect.to_chat_body(
            anthropic_body(
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
            ),
            thinking_resolver=no_signed_thinking,
        )
        self.assertEqual(translated["reasoning_effort"], "high")
        translated, _ = anthropic_dialect.to_chat_body(
            anthropic_body(
                thinking={"type": "adaptive"},
                output_config={"effort": "low"},
            ),
            thinking_resolver=no_signed_thinking,
        )
        self.assertEqual(translated["reasoning_effort"], "low")

    def test_anthropic_strips_nonsemantic_billing_system_block(self):
        def translated(metadata):
            chat, _ = anthropic_dialect.to_chat_body(
                anthropic_body(
                    system=[
                        {
                            "type": "text",
                            "text": f"x-anthropic-billing-header: {metadata}",
                        },
                        {
                            "type": "text",
                            "text": "stable agent system",
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": "dynamic status"},
                    ]
                ),
                thinking_resolver=no_signed_thinking,
            )
            return chat

        first = translated("one")
        self.assertEqual(first, translated("two"))
        self.assertEqual(
            first["messages"][0],
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "stable agent system"},
                    {"type": "text", "text": "dynamic status"},
                ],
            },
        )

    def test_anthropic_preserves_inline_system_messages(self):
        translated, _ = anthropic_dialect.to_chat_body(
            anthropic_body(
                messages=[
                    {"role": "user", "content": "hello"},
                    {"role": "system", "content": "dynamic system update"},
                    {"role": "assistant", "content": "acknowledged"},
                    {"role": "user", "content": "continue"},
                ]
            ),
            thinking_resolver=no_signed_thinking,
        )
        self.assertEqual(
            translated["messages"],
            [
                {"role": "user", "content": "hello"},
                {"role": "system", "content": "dynamic system update"},
                {"role": "assistant", "content": "acknowledged"},
                {"role": "user", "content": "continue"},
            ],
        )

        body = anthropic_body(messages=[{"content": "missing role"}])
        with self.assertRaisesRegex(APIError, "require user/assistant/system roles"):
            anthropic_dialect.to_chat_body(body, thinking_resolver=no_signed_thinking)

    def test_tool_changes_join_the_request_tools(self):
        body = request_body(
            system=[{"type": "text", "text": "Session start."}],
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Environment update"},
                        tool_addition(WEATHER),
                    ],
                },
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "say ok"},
                {"role": "system", "content": [tool_by_name("tool_removal", "time")]},
            ],
            tools=[
                {"name": "ToolSearch", "input_schema": {"type": "object"}},
                {**TIME, "defer_loading": True},
            ],
        )
        original = copy.deepcopy(body)
        chat = anthropic_dialect.to_chat_prompt(
            body, thinking_resolver=no_signed_thinking
        )
        # A system message keeps its text where it is.
        self.assertEqual(
            chat["messages"],
            [
                {"role": "system", "content": "Session start."},
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "Environment update"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "say ok"},
            ],
        )
        self.assertEqual(
            chat["tools"],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "ToolSearch",
                        "parameters": {"type": "object"},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "description": "Get the weather for a city.",
                        "parameters": WEATHER["input_schema"],
                    },
                },
            ],
        )
        self.assertEqual(body, original)

    def test_tool_changes_apply_in_conversation_order(self):
        first = {**WEATHER, "description": "first"}
        second = {**WEATHER, "description": "second"}
        query = {"name": "query", "input_schema": {"type": "object"}}
        cases = [
            # A definition replaces the tool of its name where it is listed.
            (
                [tool_addition(first), tool_addition(second)],
                [("time", None), ("weather", "second")],
            ),
            ([tool_by_name("tool_removal", "weather")], [("time", None)]),
            # A removed tool comes back by name or by a new definition.
            (
                [
                    tool_by_name("tool_removal", "time"),
                    tool_by_name("tool_addition", "time"),
                ],
                [("time", None), ("weather", WEATHER["description"])],
            ),
            (
                [tool_by_name("tool_removal", "weather"), tool_addition(second)],
                [("time", None), ("weather", "second")],
            ),
            # A tool a message defines can be named by a later one.
            (
                [
                    tool_addition(query),
                    tool_by_name("tool_removal", "query"),
                    tool_by_name("tool_addition", "query"),
                ],
                [("time", None), ("weather", WEATHER["description"]), ("query", None)],
            ),
        ]
        for changes, expected in cases:
            messages = [{"role": "user", "content": "hi"}]
            for change in changes:
                messages += [
                    {"role": "system", "content": [change]},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "go on"},
                ]
            body = request_body(messages=messages, tools=[TIME, WEATHER])
            with self.subTest(changes=changes):
                chat = anthropic_dialect.to_chat_prompt(
                    body, thinking_resolver=no_signed_thinking
                )
                self.assertEqual(
                    [
                        (tool["function"]["name"], tool["function"].get("description"))
                        for tool in chat["tools"]
                    ],
                    expected,
                )

        # tool_choice is checked against the tools offered at the end.
        body = request_body(
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "system",
                    "content": [tool_by_name("tool_removal", "weather")],
                },
            ],
            tools=[TIME, WEATHER],
            tool_choice={"type": "tool", "name": "weather"},
        )
        chat = anthropic_dialect.to_chat_prompt(
            body, thinking_resolver=no_signed_thinking
        )
        with self.assertRaisesRegex(APIError, "invalid named tool_choice"):
            normalize_tools(
                chat["tools"], chat["tool_choice"], chat["parallel_tool_calls"]
            )

    def test_tool_changes_require_valid_blocks_in_system_messages(self):
        invalid = {
            "tool_addition.tool must be": [
                {"type": "tool_addition"},
                {"type": "tool_addition", "tool": {"type": "tool_reference"}},
                {
                    "type": "tool_addition",
                    "tool": {
                        "type": "mcp_tool_reference",
                        "server_name": "files",
                        "name": "read",
                    },
                },
            ],
            "tool_removal.tool must be": [
                {
                    "type": "tool_removal",
                    "tool": {"type": "tool_definition", "definition": WEATHER},
                }
            ],
            "which is not declared": [
                tool_by_name("tool_addition", "weather"),
                tool_by_name("tool_removal", "weather"),
            ],
            "invalid Anthropic tool": [
                {"type": "tool_addition", "tool": {"type": "tool_definition"}},
                tool_addition({"description": "no name"}),
            ],
            "only custom function tools": [
                tool_addition({"name": "web", "type": "web_search_20250305"})
            ],
            "unsupported content": [{"type": "image"}],
        }
        for error, blocks in invalid.items():
            for block in blocks:
                body = request_body(
                    messages=[
                        {"role": "user", "content": "hi"},
                        {"role": "system", "content": [block]},
                    ],
                    tools=[TIME],
                )
                with (
                    self.subTest(block=block),
                    self.assertRaisesRegex(APIError, error) as caught,
                ):
                    anthropic_dialect.to_chat_prompt(
                        body, thinking_resolver=no_signed_thinking
                    )
                self.assertEqual(caught.exception.status, 400)

        # Only a system message changes tools.
        change = tool_addition(WEATHER)
        placements = {
            "system": request_body(system=[change]),
            "user": request_body(messages=[{"role": "user", "content": [change]}]),
            "assistant": request_body(
                messages=[
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [change]},
                    {"role": "user", "content": "go on"},
                ]
            ),
        }
        for placement, body in placements.items():
            with (
                self.subTest(placement=placement),
                self.assertRaisesRegex(APIError, "unsupported") as caught,
            ):
                anthropic_dialect.to_chat_prompt(
                    body, thinking_resolver=no_signed_thinking
                )
            self.assertEqual(caught.exception.status, 400)

        # A repeated tool name is rejected with tool changes as without them.
        body = request_body(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "system", "content": [tool_addition(WEATHER)]},
            ],
            tools=[TIME, TIME],
        )
        with self.assertRaisesRegex(APIError, "duplicate tool name: time"):
            anthropic_dialect.to_chat_prompt(body, thinking_resolver=no_signed_thinking)

    def test_anthropic_thinking_off_is_not_reenabled_by_effort(self):
        tokenizer = TemplateTokenizer(reasoning_template())
        app = make_frontend(tokenizer, None, "test-model", 128, 1, 2, vision=True)
        for thinking in (None, {"type": "disabled"}):
            body = anthropic_body(output_config={"effort": "high"})
            if thinking is not None:
                body["thinking"] = thinking
            chat, _ = anthropic_dialect.to_chat_body(
                body, thinking_resolver=no_signed_thinking
            )
            job = app.prepare(chat, deadline=FOREVER)
            self.assertFalse(job.thinking)
            self.assertEqual(
                app.count_tokens(
                    anthropic_dialect.to_chat_prompt(
                        body, thinking_resolver=no_signed_thinking
                    ),
                    deadline=FOREVER,
                ),
                len(job.prompt_tokens),
            )
            self.assertFalse(tokenizer.templates[-1][1]["enable_thinking"])

    def test_anthropic_effort_is_validated_even_when_thinking_is_off(self):
        for thinking in (
            None,
            {"type": "disabled"},
            {"type": "enabled", "budget_tokens": 1024},
            {"type": "adaptive"},
        ):
            for effort in ("invalid", "none", "ultra", {}):
                body = anthropic_body(output_config={"effort": effort})
                if thinking is not None:
                    body["thinking"] = thinking
                with (
                    self.subTest(thinking=thinking, effort=effort),
                    self.assertRaisesRegex(APIError, "output_config.effort"),
                ):
                    anthropic_dialect.to_chat_prompt(
                        body, thinking_resolver=no_signed_thinking
                    )


class AnthropicHTTPContractTest(HarnessTestCase):
    def test_a_tool_announced_mid_session_takes_any_name_its_calls_carry(self):
        # A tool_addition announcing mcp.search, then a user turn (#392).
        harness = self.harness(FakeRuntime())
        announced = {"name": "mcp.search", "input_schema": {"type": "object"}}
        body = request_body(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "system", "content": [tool_addition(announced)]},
                {"role": "user", "content": "say ok"},
            ]
        )
        for path in ("/v1/messages/count_tokens", "/v1/messages"):
            with self.subTest(path=path):
                first = len(harness.tokenizer.templates)
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, 200, payload)
                _, kwargs = harness.tokenizer.templates[first]
                self.assertEqual(
                    [tool["function"]["name"] for tool in kwargs["tools"]],
                    ["mcp.search"],
                )

    def test_chat_template_kwargs_reach_the_template(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for path in ("/v1/messages", "/v1/messages/count_tokens"):
            with self.subTest(path=path):
                status, _, payload = harness.request(
                    "POST", path, request_body(chat_template_kwargs={"custom": 1})
                )
                self.assertEqual(status, 200, payload)
                _, kwargs = harness.tokenizer.templates[-1]
                self.assertEqual(kwargs["custom"], 1)

    def test_tool_search_count_and_generation_allow_discovered_tool_calls(self):
        runtime = FakeRuntime(Plan([[5]]), Plan([[5]]))
        tokenizer = FakeTokenizer()
        harness = self.harness(runtime, tokenizer=tokenizer)
        body = tool_search_body([{"type": "tool_reference", "tool_name": "weather"}])
        status, _, payload = harness.request("POST", "/v1/messages/count_tokens", body)
        self.assertEqual(status, 200, payload)
        count = json.loads(payload)["input_tokens"]
        counted = copy.deepcopy(tokenizer.templates[-1])
        self.assertEqual(counted[0][-1]["content"], "\nAvailable tool: weather\n")
        weather = next(
            tool["function"]
            for tool in counted[1]["tools"]
            if tool["function"]["name"] == "weather"
        )
        self.assertEqual(weather["parameters"], body["tools"][1]["input_schema"])
        self.assertEqual(runtime.requests, [])
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, payload = harness.request(
                    "POST", "/v1/messages", {**body, "stream": stream}
                )
                self.assertEqual(status, 200, payload)
                self.assertEqual(tokenizer.templates[-1], counted)
                if stream:
                    events = stream_events(payload)
                    usage = events[0]["message"]["usage"]
                    call = next(
                        event["content_block"]
                        for event in events
                        if event["type"] == "content_block_start"
                        and event["content_block"]["type"] == "tool_use"
                    )
                else:
                    response = json.loads(payload)
                    usage = response["usage"]
                    call = response["content"][0]
                    self.assertEqual(call["input"], {"city": "Paris"})
                self.assertEqual(call["name"], "weather")
                self.assertEqual(
                    count, usage["input_tokens"] + usage["cache_read_input_tokens"]
                )
        self.assertEqual(len(runtime.requests), 2)

    def test_tool_additions_count_and_generation_allow_added_tool_calls(self):
        runtime = FakeRuntime(Plan([[5]]), Plan([[5]]))
        # Unlike FakeTokenizer's, this template renders a later system message in
        # place, so the startup probe serves the request.
        tokenizer = TemplateTokenizer(reasoning_template())
        harness = self.harness(runtime, tokenizer=tokenizer)
        body = request_body(
            messages=[
                {"role": "user", "content": "Check Paris."},
                {"role": "assistant", "content": "Checking."},
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Environment update"},
                        tool_addition(WEATHER),
                    ],
                },
                {"role": "user", "content": "Check Paris again."},
            ],
            tools=[TIME],
        )
        status, _, payload = harness.request("POST", "/v1/messages/count_tokens", body)
        self.assertEqual(status, 200, payload)
        count = json.loads(payload)["input_tokens"]
        counted = copy.deepcopy(tokenizer.templates[-1])
        messages, kwargs = counted
        self.assertEqual(
            messages[2], {"role": "system", "content": "Environment update"}
        )
        weather = next(
            tool["function"]
            for tool in kwargs["tools"]
            if tool["function"]["name"] == "weather"
        )
        self.assertEqual(weather["parameters"], WEATHER["input_schema"])
        self.assertEqual(runtime.requests, [])
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, payload = harness.request(
                    "POST", "/v1/messages", {**body, "stream": stream}
                )
                self.assertEqual(status, 200, payload)
                self.assertEqual(tokenizer.templates[-1], counted)
                if stream:
                    events = stream_events(payload)
                    usage = events[0]["message"]["usage"]
                    call = next(
                        event["content_block"]
                        for event in events
                        if event["type"] == "content_block_start"
                        and event["content_block"]["type"] == "tool_use"
                    )
                else:
                    response = json.loads(payload)
                    usage = response["usage"]
                    call = response["content"][0]
                    self.assertEqual(call["input"], {"city": "Paris"})
                self.assertEqual(call["name"], "weather")
                self.assertEqual(
                    count, usage["input_tokens"] + usage["cache_read_input_tokens"]
                )
        self.assertEqual(len(runtime.requests), 2)

    def test_invalid_tool_result_blocks_reject_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for block in (
            {"type": "tool_reference"},
            {"type": "tool_reference", "tool_name": False},
            {"type": "unsupported_content"},
        ):
            for path in ("/v1/messages", "/v1/messages/count_tokens"):
                with self.subTest(block=block, path=path):
                    status, _, payload = harness.request(
                        "POST", path, tool_search_body([block])
                    )
                    self.assertEqual(status, 400, payload)
                    self.assertEqual(
                        json.loads(payload)["error"]["type"], "invalid_request_error"
                    )
        self.assertEqual(runtime.requests, [])

    def test_trailing_assistant_prefill_is_refused(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        body = request_body(
            messages=[
                {"role": "user", "content": "Answer in JSON."},
                {"role": "assistant", "content": "{"},
            ]
        )
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, payload = harness.request(
                    "POST", "/v1/messages", {**body, "stream": stream}
                )
                self.assertEqual(status, 400, payload)
                error = json.loads(payload)["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertIn("prefill", error["message"])
        self.assertEqual(runtime.requests, [])
        status, _, payload = harness.request("POST", "/v1/messages/count_tokens", body)
        self.assertEqual(status, 200, payload)
        self.assertGreater(json.loads(payload)["input_tokens"], 0)

    def test_redacted_history_count_and_generation_use_same_visible_prompt(self):
        tokenizer = FakeTokenizer()
        harness = self.harness(tokenizer=tokenizer)
        body = request_body(
            messages=[
                {"role": "user", "content": "Hello"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "opaque"},
                        {"type": "text", "text": "Hi"},
                    ],
                },
                {"role": "user", "content": "Continue"},
            ]
        )
        status, _, payload = harness.request(
            "POST", "/v1/messages/count_tokens?beta=true", body
        )
        self.assertEqual(status, 200, payload)
        count = json.loads(payload)["input_tokens"]
        counted = copy.deepcopy(tokenizer.templates[-1])
        self.assertEqual(counted[0][1], {"role": "assistant", "content": "Hi"})
        for stream in (False, True):
            status, _, payload = harness.request(
                "POST", "/v1/messages", {**body, "stream": stream}
            )
            self.assertEqual(status, 200, payload)
            self.assertEqual(tokenizer.templates[-1], counted)
            usage = (
                stream_events(payload)[0]["message"]["usage"]
                if stream
                else json.loads(payload)["usage"]
            )
            self.assertEqual(
                count, usage["input_tokens"] + usage["cache_read_input_tokens"]
            )

    def test_keep_all_forwards_history_and_agrees_with_generation_count(self):
        class InputTokenizer(FakeTokenizer):
            def apply_chat_template(
                self, messages, add_generation_prompt=False, **kwargs
            ):
                prompt = super().apply_chat_template(
                    messages, add_generation_prompt=add_generation_prompt, **kwargs
                )
                return json.dumps([messages, kwargs], sort_keys=True) + prompt

            def __call__(self, text, **_kwargs):
                return {"input_ids": list(text.encode())}

        context = {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}
        history = [
            {"role": "user", "content": "First question."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "OLD_REASON_MARKER"},
                    {"type": "text", "text": "First answer."},
                ],
            },
            {"role": "user", "content": "Next question."},
        ]
        runtime = FakeRuntime()
        tokenizer = InputTokenizer()
        harness = self.harness(runtime, tokenizer=tokenizer, max_context=8192)
        default = request_body(messages=history)
        status, _, payload = harness.request(
            "POST", "/v1/messages/count_tokens", default
        )
        self.assertEqual(status, 200, payload)
        self.assertNotIn("preserve_thinking", tokenizer.templates[-1][1])
        body = {**default, "context_management": context}
        before = copy.deepcopy(body)
        status, _, payload = harness.request(
            "POST", "/v1/messages/count_tokens?beta=true", body
        )
        self.assertEqual(status, 200, payload)
        count = json.loads(payload)["input_tokens"]
        counted_template = copy.deepcopy(tokenizer.templates[-1])
        self.assertEqual(
            counted_template[0][1]["reasoning_content"], "OLD_REASON_MARKER"
        )
        self.assertIs(counted_template[1]["preserve_thinking"], True)
        self.assertEqual(runtime.requests, [])
        status, _, payload = harness.request("POST", "/v1/messages", body)
        self.assertEqual(status, 200, payload)
        usage = json.loads(payload)["usage"]
        self.assertEqual(
            count, usage["input_tokens"] + usage["cache_read_input_tokens"]
        )
        self.assertEqual(tokenizer.templates[-1], counted_template)
        self.assertEqual(body, before)

    def test_context_edits_splash_does_not_make_are_ignored(self):
        # Splash clears neither thinking nor tool results, so the model reads
        # the conversation as sent; only an edit keeping all thinking counts.
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        ignored = [
            [],
            False,
            "all",
            {"edits": None},
            {"edits": {}},
            {"edits": [None]},
            {"edits": [{"type": "clear_thinking_20251015"}]},
            {
                "edits": [
                    {
                        "type": "clear_thinking_20251015",
                        "keep": {"type": "thinking_turns", "value": 1},
                    }
                ]
            },
            {"edits": [{"type": "clear_tool_uses_20250919"}]},
            {"edits": [{"type": "compact_20260112"}]},
        ]
        for context in ignored:
            for path in ("/v1/messages", "/v1/messages/count_tokens?beta=true"):
                with self.subTest(context=context, path=path):
                    status, _, payload = harness.request(
                        "POST", path, request_body(context_management=context)
                    )
                    self.assertEqual(status, 200, payload)
                    _, kwargs = harness.tokenizer.templates[-1]
                    self.assertNotIn("preserve_thinking", kwargs)
        self.assertEqual(len(runtime.requests), len(ignored))

    def test_responses_refuses_truncation_and_ignores_context_management(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        body = {
            "model": "test-model",
            "input": "hello",
            "reasoning": {"effort": "none"},
        }
        for fields in (
            {"truncation": value} for value in ("auto", "unknown", True, [], {})
        ):
            with self.subTest(fields=fields):
                status, _, payload = harness.request(
                    "POST", "/v1/responses", {**body, **fields}
                )
                self.assertEqual(status, 400, payload)
        self.assertEqual(runtime.requests, [])
        # Splash compacts nothing: the model reads the input as sent.
        accepted = (
            {},
            {"truncation": None, "context_management": None},
            {"truncation": "disabled", "context_management": []},
            {"context_management": [{"type": "compaction", "compact_threshold": 1}]},
            {"context_management": "auto"},
        )
        for fields in accepted:
            status, _, payload = harness.request(
                "POST", "/v1/responses", {**body, **fields}
            )
            self.assertEqual(status, 200, payload)
        self.assertEqual(len(runtime.requests), len(accepted))

    def test_pdf_user_and_tool_result_count_the_prepared_image(self):
        runtime = FakeRuntime()
        harness = self.harness(
            runtime,
            tokenizer=ImagePadTokenizer(),
            max_context=4096,
        )
        document = document_block()
        for messages in (
            [{"role": "user", "content": [document]}],
            [
                {"role": "user", "content": "Read the document."},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "pdf", "name": "Read", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "pdf",
                            "content": [document],
                        }
                    ],
                },
            ],
        ):
            with self.subTest(tool_result=len(messages) > 1):
                body = request_body(messages=messages)
                translated, _ = anthropic_dialect.to_chat_body(
                    body, thinking_resolver=no_signed_thinking
                )
                # Conversion leaves the PDF to request preparation.
                self.assertEqual(
                    translated["messages"][-1]["content"],
                    [
                        {
                            "type": "file",
                            "file": {
                                "file_data": documents.PDF_DATA_URL_PREFIX
                                + document["source"]["data"]
                            },
                        }
                    ],
                )
                parts = documents.render_files(
                    normalize_messages(translated["messages"], vision=True),
                    deadline=FOREVER,
                    without_slot=nullcontext,
                )[-1]["content"]
                self.assertIn("ALPHA 42", parts[0]["text"])
                self.assertEqual(parts[1]["type"], "image_url")
                status, _, payload = harness.request(
                    "POST", "/v1/messages/count_tokens?beta=true", body
                )
                self.assertEqual(status, 200, payload)
                counted = json.loads(payload)["input_tokens"]
                job = harness.app.prepare(translated, deadline=FOREVER)
                self.assertEqual(len(job.prompt_tokens), counted)
                self.assertGreater(counted, 2)
                self.assertEqual(len(job.image_spans), 1)
                del job
        self.assertEqual(runtime.requests, [])

    def test_all_adaptive_efforts_generate_and_count(self):
        harness = self.harness(FakeRuntime(*(Plan([[1, 2, 3]]) for _ in range(5))))
        for effort, expected in (
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "max"),
        ):
            with self.subTest(effort=effort):
                body = request_body(
                    thinking={"type": "adaptive"}, output_config={"effort": effort}
                )
                for path in ("/v1/messages", "/v1/messages/count_tokens?beta=true"):
                    status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 200, payload)
                    self.assertEqual(
                        harness.tokenizer.templates[-1][1]["reasoning_effort"], expected
                    )

    def test_invalid_efforts_reject_without_native_admission(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for effort in (True, 3, [], "invalid"):
            for thinking in (
                None,
                {"type": "adaptive"},
                {"type": "enabled", "budget_tokens": 1024},
            ):
                for path in ("/v1/messages", "/v1/messages/count_tokens"):
                    with self.subTest(effort=effort, thinking=thinking, path=path):
                        status, _, payload = harness.request(
                            "POST",
                            path,
                            request_body(
                                thinking=thinking, output_config={"effort": effort}
                            ),
                        )
                        self.assertEqual(status, 400, payload)
                        self.assertIn(
                            "output_config.effort",
                            json.loads(payload)["error"]["message"],
                        )
        self.assertEqual(runtime.requests, [])
        self.assertEqual(harness.tokenizer.templates, [])

    def test_structured_output_aliases_stream_and_count(self):
        runtime = FakeRuntime(*(Plan([[10]]) for _ in range(4)))
        factory = FakeConstraintFactory()
        harness = self.harness(runtime, constraint_factory=factory)
        for fields in (
            {"output_config": {"format": FORMAT}},
            {"output_format": FORMAT},
        ):
            for stream in (False, True):
                with self.subTest(fields=fields, stream=stream):
                    body = request_body(stream=stream, **fields)
                    status, _, payload = harness.request("POST", "/v1/messages", body)
                    self.assertEqual(status, 200, payload)
                    if stream:
                        events = stream_events(payload)
                        text = "".join(
                            event["delta"]["text"]
                            for event in events
                            if event["type"] == "content_block_delta"
                            and event["delta"]["type"] == "text_delta"
                        )
                        self.assertEqual(events[-1]["type"], "message_stop")
                    else:
                        response = json.loads(payload)
                        text = response["content"][0]["text"]
                        self.assertEqual(response["stop_reason"], "end_turn")
                    self.assertEqual(json.loads(text), {"x": 3})
                    status, _, payload = harness.request(
                        "POST", "/v1/messages/count_tokens?beta=true", body
                    )
                    self.assertEqual(status, 200, payload)
                    self.assertEqual(json.loads(payload), {"input_tokens": 2})
        self.assertEqual(len(runtime.requests), 4)
        self.assertTrue(all("%json" in grammar for grammar in factory.grammars))
        self.assertEqual(len(set(factory.grammars)), 1)

    def test_invalid_schema_rejects_before_native_admission(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for schema in (
            {"type": "not-a-json-type"},
            {"$ref": "https://example.com/schema"},
        ):
            with self.subTest(schema=schema):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/messages",
                    request_body(
                        output_config={
                            "format": {"type": "json_schema", "schema": schema}
                        }
                    ),
                )
                self.assertEqual(status, 400, payload)
        self.assertEqual(runtime.requests, [])

    def test_structured_output_rejects_invalid_model_output(self):
        factory = FakeConstraintFactory()
        runtime = FakeRuntime(Plan([[4]]), Plan([[10]]), Plan([[4]]))
        harness = self.harness(runtime, constraint_factory=factory)
        for stream, schema in (
            (False, SCHEMA),
            (False, {"type": "object", "properties": {"x": {"const": 42}}}),
            (True, SCHEMA),
        ):
            with self.subTest(stream=stream, schema=schema):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/messages",
                    request_body(
                        stream=stream,
                        output_format={"type": "json_schema", "schema": schema},
                    ),
                )
                if stream:
                    self.assertEqual(status, 200, payload)
                    events = stream_events(payload)
                    self.assertEqual(events[-1]["type"], "error")
                    self.assertNotIn(
                        "message_stop", [event["type"] for event in events]
                    )
                else:
                    self.assertEqual(status, 500, payload)
                self.assertIn(b"api_error", payload)

    def test_output_limit_retains_partial_json(self):
        harness = self.harness(
            FakeRuntime(Plan([[12]], reason="length")),
            constraint_factory=FakeConstraintFactory(),
        )
        status, _, payload = harness.request(
            "POST", "/v1/messages", request_body(output_format=FORMAT)
        )
        self.assertEqual(status, 200, payload)
        response = json.loads(payload)
        self.assertEqual(response["stop_reason"], "max_tokens")
        self.assertEqual(response["content"][0]["text"], '{"x":')

    def test_typed_tools_reject_but_custom_web_search_remains_valid(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for tool_type in (
            "web_fetch_20250910",
            "code_execution_20250825",
            "computer_20250124",
            "future_tool",
            [],
        ):
            for path in ("/v1/messages", "/v1/messages/count_tokens"):
                with self.subTest(tool_type=tool_type, path=path):
                    status, _, payload = harness.request(
                        "POST",
                        path,
                        request_body(tools=[{"type": tool_type, "name": "web_search"}]),
                    )
                    self.assertEqual(status, 400, payload)
                    self.assertIn(b"only custom function tools", payload)
        self.assertEqual(runtime.requests, [])
        # The web_search server tool is the built-in's, never a typed tool
        # the request fails on: with the server's switch off it stands
        # aside and the model answers without it.
        status, _, payload = harness.request(
            "POST",
            "/v1/messages",
            request_body(
                tools=[{"type": "web_search_20250305", "name": "web_search"}]
            ),
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(runtime.requests), 1)
        for extra in ({}, {"type": "custom"}, {"type": None}):
            status, _, payload = harness.request(
                "POST",
                "/v1/messages",
                request_body(
                    tools=[
                        {
                            "name": "web_search",
                            "input_schema": {"type": "object"},
                            **extra,
                        }
                    ]
                ),
            )
            self.assertEqual(status, 200, payload)
        self.assertEqual(len(runtime.requests), 4)

    def test_unsupported_thinking_display_rejects_without_reasoning_leak(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for thinking_type in ("enabled", "adaptive", "disabled"):
            for display in ("omitted", "updates", "unknown", None, 0, []):
                # A null display is one left out, which any thinking takes.
                if display is None or (
                    display in ("omitted", "updates") and thinking_type != "disabled"
                ):
                    continue
                for stream in (False, True):
                    with self.subTest(
                        thinking_type=thinking_type, display=display, stream=stream
                    ):
                        status, _, payload = harness.request(
                            "POST",
                            "/v1/messages",
                            request_body(
                                stream=stream,
                                thinking={"type": thinking_type, "display": display},
                            ),
                        )
                        self.assertEqual(status, 400, payload)
                        self.assertNotIn(b"because ", payload)
        self.assertEqual(runtime.requests, [])
        for thinking in (
            {"type": "enabled", "budget_tokens": 1024},
            {"type": "adaptive"},
            {"type": "disabled"},
            {"type": "enabled", "budget_tokens": 1024, "display": None},
            {"type": "adaptive", "display": None},
            {"type": "disabled", "display": None},
        ):
            status, _, payload = harness.request(
                "POST",
                "/v1/messages",
                request_body(thinking=thinking, max_tokens=2048),
            )
            self.assertEqual(status, 200, payload)

    def test_anthropic_messages_nonstream_stream_and_errors(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime)
        status, content_type, payload = harness.request(
            "POST", "/v1/messages", anthropic_body()
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(content_type, "application/json")
        message = json.loads(payload)
        self.assertEqual(message["type"], "message")
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(
            message["content"], [{"type": "text", "text": "plain answer\n"}]
        )
        self.assertEqual(message["stop_reason"], "end_turn")
        self.assertEqual(
            message["usage"],
            {
                "input_tokens": 1,
                "cache_read_input_tokens": 1,
                "prefix_tokens": 1,
                "state_source": "memory",
                "lost_state": False,
                "reuse_end": "prefix_end",
                "reuse_end_tokens": 1,
                "output_tokens": 1,
                "output_tokens_details": {"thinking_tokens": 0},
            },
        )

        # Standard Anthropic query parameters do not change endpoint routing.
        status, _, payload = harness.request(
            "POST", "/v1/messages?beta=true", anthropic_body()
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(json.loads(payload)["type"], "message")

        status, content_type, payload = harness.request(
            "POST", "/v1/messages", anthropic_body(stream=True)
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(content_type, "text/event-stream")
        events = response_events(payload)
        self.assertEqual(events[0]["type"], "message_start")
        self.assertEqual(events[-2]["type"], "message_delta")
        self.assertEqual(events[-2]["delta"]["stop_reason"], "end_turn")
        self.assertEqual(events[-1], {"type": "message_stop"})
        text = "".join(
            event["delta"]["text"]
            for event in events
            if event["type"] == "content_block_delta"
            and event["delta"]["type"] == "text_delta"
        )
        self.assertEqual(text, "plain answer\n")

        body = anthropic_body()
        del body["max_tokens"]
        status, _, payload = harness.request("POST", "/v1/messages", body)
        self.assertEqual(status, 400)
        error = json.loads(payload)
        self.assertEqual(error["type"], "error")
        self.assertEqual(error["error"]["type"], "invalid_request_error")

    def test_anthropic_count_tokens_matches_generation_without_admission(self):
        class InputTokenizer(FakeTokenizer):
            def apply_chat_template(
                self, messages, add_generation_prompt=False, **kwargs
            ):
                prompt = super().apply_chat_template(
                    messages, add_generation_prompt=add_generation_prompt, **kwargs
                )
                return json.dumps([messages, kwargs], sort_keys=True) + prompt

            def __call__(self, text, **kwargs):
                return {"input_ids": list(text.encode())}

        runtime = FakeRuntime()
        factory = FakeConstraintFactory()
        harness = self.harness(
            runtime,
            tokenizer=InputTokenizer(),
            constraint_factory=factory,
            max_context=32768,
        )
        tools = [
            {
                "name": "read_file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            }
        ]
        history = [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Inspect the file."},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "read_file",
                        "input": {"path": "hello.py"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "hello"},
                    {"type": "text", "text": "Summarize."},
                ],
            },
        ]
        cases = [
            {},
            {
                "system": [{"type": "text", "text": "Be concise."}],
                "thinking": {"type": "enabled", "budget_tokens": 1024},
            },
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
            {
                "tools": tools,
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "integer"}},
                            "required": ["answer"],
                        },
                    }
                },
            },
            *(
                {"messages": history, "tools": tools, "tool_choice": choice}
                for choice in (
                    {"type": "none"},
                    {"type": "auto"},
                    {"type": "any"},
                    {"type": "tool", "name": "read_file"},
                )
            ),
        ]
        counts = []
        for index, extra in enumerate(cases):
            with self.subTest(extra=extra):
                body = anthropic_body(**extra)
                del body["max_tokens"]
                with (
                    mock.patch.object(
                        request_frontend, "Job", side_effect=AssertionError("Job")
                    ),
                    mock.patch.object(
                        factory, "create", side_effect=AssertionError("grammar")
                    ),
                ):
                    for suffix in ("", "?beta=true"):
                        status, _, payload = harness.request(
                            "POST", "/v1/messages/count_tokens" + suffix, body
                        )
                        self.assertEqual(status, 200, payload)
                        counted = json.loads(payload)
                        self.assertEqual(set(counted), {"input_tokens"})
                chat, _ = anthropic_dialect.to_chat_body(
                    {**body, "max_tokens": 2048}, thinking_resolver=no_signed_thinking
                )
                job = harness.app.prepare(chat, deadline=FOREVER)
                self.assertEqual(counted["input_tokens"], len(job.prompt_tokens))
                self.assertEqual(job.request_id, index + 1)
                counts.append(counted["input_tokens"])
        self.assertGreater(len(set(counts)), 2)
        self.assertEqual(runtime.requests, [])
        self._wait_for_http_active(harness.server.requests, 0)

    def test_anthropic_count_tokens_can_measure_over_context_images(self):
        harness = self.harness(
            FakeRuntime(), tokenizer=ImagePadTokenizer(), max_context=16
        )
        data = png_data_url().partition(";base64,")[2]
        image = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": data,
            },
        }
        body = anthropic_body(messages=[{"role": "user", "content": [image, image]}])
        del body["max_tokens"]
        with mock.patch.object(
            harness.app, "_expand_image_pads", side_effect=AssertionError("expansion")
        ):
            status, _, payload = harness.request(
                "POST", "/v1/messages/count_tokens", body
            )
        self.assertEqual(status, 200, payload)
        self.assertEqual(json.loads(payload), {"input_tokens": 130})
        self.assertEqual(harness.app.images.stats()["request_bytes"], 0)
        chat, _ = anthropic_dialect.to_chat_body(
            {**body, "max_tokens": 1}, thinking_resolver=no_signed_thinking
        )
        with self.assertRaisesRegex(APIError, "context window"):
            harness.app.prepare(chat, deadline=FOREVER)
        serve_context(harness.app, 256)
        job = harness.app.prepare(chat, deadline=FOREVER)
        self.assertEqual(len(job.prompt_tokens), 130)
        del job
        self.assertEqual(harness.app.images.stats()["request_bytes"], 0)
        self.assertEqual(harness.backend.runtime.requests, [])

    def test_anthropic_count_tokens_validates_input_and_releases_capacity(self):
        harness = self.harness(FakeRuntime())
        valid = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
        }
        for body, expected in (
            ([], 400),
            ({}, 400),
            ({"messages": valid["messages"]}, 400),
            ({"model": "test-model"}, 400),
            ({**valid, "messages": []}, 400),
            ({**valid, "model": "other-model"}, 404),
            ({**valid, "tools": "bad"}, 400),
            ({**valid, "thinking": {"type": "bad"}}, 400),
            (
                {
                    **valid,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "invalid",
                                    },
                                }
                            ],
                        }
                    ],
                },
                400,
            ),
        ):
            with self.subTest(body=body):
                status, _, payload = harness.request(
                    "POST", "/v1/messages/count_tokens?beta=true", body
                )
                self.assertEqual(status, expected, payload)
                self.assertEqual(json.loads(payload)["type"], "error")
                self._wait_for_http_active(harness.server.requests, 0)
                self.assertEqual(harness.app.preparation_active, 0)
        with mock.patch.object(
            FakeTokenizer, "__call__", return_value={"input_ids": list(range(256))}
        ):
            status, _, payload = harness.request(
                "POST", "/v1/messages/count_tokens", valid
            )
        self.assertEqual((status, json.loads(payload)), (200, {"input_tokens": 256}))
        for _ in range(harness.app.preparation_capacity):
            harness.app.preparation_slots.acquire()
        try:
            status, _, payload = harness.request(
                "POST", "/v1/messages/count_tokens", {**valid, "timeout": 0.02}
            )
            self.assertEqual(status, 504, payload)
        finally:
            for _ in range(harness.app.preparation_capacity):
                harness.app.preparation_slots.release()
        self._wait_for_http_active(harness.server.requests, 0)
        self.assertEqual(harness.app.preparation_waiting, 0)
        self.assertEqual(harness.backend.runtime.requests, [])

    def test_stop_sequences_follow_messages_and_errors_name_them(self):
        """stop_sequences is an array of strings that each hold a character
        other than whitespace, as Messages requires, within Splash's limits
        on stops; its errors name it."""
        runtime = FakeRuntime(*(Plan([[10]]) for _ in range(3)))
        harness = self.harness(runtime)
        shape = "stop_sequences must be an array of strings"
        blank = "each of stop_sequences must contain non-whitespace"
        for stops, message in (
            ("end", shape),
            (["end", 1], shape),
            (["end"] * 5, "stop_sequences must be up to four strings"),
            ([""], blank),
            (["end", "\n"], blank),
            ([" \t"], blank),
            (
                ["x" * (MAX_STOP_CHARACTERS + 1)],
                "each of stop_sequences must be at most "
                f"{MAX_STOP_CHARACTERS} characters",
            ),
        ):
            with self.subTest(stops=repr(stops)[:40]):
                status, _, payload = harness.request(
                    "POST", "/v1/messages", request_body(stop_sequences=stops)
                )
                self.assertEqual(status, 400, payload)
                self.assertEqual(json.loads(payload)["error"]["message"], message)
        self.assertEqual(runtime.requests, [])
        for stops in (None, [], ["\nend "] * 4):
            with self.subTest(stops=stops):
                status, _, payload = harness.request(
                    "POST", "/v1/messages", request_body(stop_sequences=stops)
                )
                self.assertEqual(status, 200, payload)
        self.assertEqual(len(runtime.requests), 3)

    def test_anthropic_adaptive_effort_rejects_non_strings_before_admission(self):
        runtime = FakeRuntime(Plan(batches=[(3,)]))
        harness = self.harness(runtime)
        for effort in ([], {}, True, 1):
            with self.subTest(effort=effort):
                status, _, raw = harness.request(
                    "POST",
                    "/v1/messages",
                    anthropic_body(
                        thinking={"type": "adaptive"},
                        output_config={"effort": effort},
                    ),
                )
                self.assertEqual(status, 400)
                self.assertEqual(
                    json.loads(raw)["error"]["type"], "invalid_request_error"
                )
        self.assertEqual(runtime.requests, [])
        # A null effort is the default one.
        for effort in ("low", None):
            status, _, _ = harness.request(
                "POST",
                "/v1/messages",
                anthropic_body(
                    thinking={"type": "adaptive"}, output_config={"effort": effort}
                ),
            )
            self.assertEqual(status, 200)
        self.assertEqual(len(runtime.requests), 2)

    def test_anthropic_cache_usage_and_matched_stop_sequence(self):
        for stream in (False, True):
            for matched_tokens in (0, 1):
                with self.subTest(stream=stream, matched_tokens=matched_tokens):
                    runtime = FakeRuntime(
                        Plan(
                            [[14], [15], [4]], delay=0.01, matched_tokens=matched_tokens
                        )
                    )
                    harness = self.harness(runtime)
                    status, _, payload = harness.request(
                        "POST",
                        "/v1/messages",
                        anthropic_body(
                            stream=stream, stop_sequences=["unused", "second"]
                        ),
                    )
                    self.assertEqual(status, 200, payload)
                    if stream:
                        events = response_events(payload)
                        usage = {
                            **events[0]["message"]["usage"],
                            **events[-2]["usage"],
                        }
                        finish = events[-2]["delta"]
                        content = "".join(
                            event["delta"]["text"]
                            for event in events
                            if event["type"] == "content_block_delta"
                        )
                    else:
                        finish = json.loads(payload)
                        usage = finish["usage"]
                        content = finish["content"][0]["text"]
                    self.assertEqual(
                        usage,
                        {
                            "input_tokens": 2 - matched_tokens,
                            "cache_read_input_tokens": matched_tokens,
                            "prefix_tokens": matched_tokens,
                            "state_source": "memory" if matched_tokens else None,
                            "lost_state": False,
                            "reuse_end": (
                                "prefix_end" if matched_tokens else "nothing_matched"
                            ),
                            "reuse_end_tokens": matched_tokens,
                            "output_tokens": 2,
                            "output_tokens_details": {"thinking_tokens": 0},
                        },
                    )
                    self.assertEqual(finish["stop_reason"], "stop_sequence")
                    self.assertEqual(finish["stop_sequence"], "second")
                    self.assertEqual(content, "first ")
                    self.assertEqual((runtime.stop_count, runtime.cancel_count), (1, 0))

    def test_usage_reports_the_tokens_spent_thinking(self):
        # The same output as Chat, whose reasoning_tokens count them too.
        runtime = FakeRuntime(*(Plan([[1, 2, 3]]) for _ in range(3)))
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200, payload)
        expected = json.loads(payload)["usage"]["completion_tokens_details"][
            "reasoning_tokens"
        ]
        self.assertGreater(expected, 0)
        thinking = {"thinking": {"type": "adaptive"}}
        status, _, payload = harness.request(
            "POST", "/v1/messages", anthropic_body(**thinking)
        )
        self.assertEqual(status, 200, payload)
        usage = json.loads(payload)["usage"]
        self.assertEqual(usage["output_tokens_details"], {"thinking_tokens": expected})
        status, _, payload = harness.request(
            "POST", "/v1/messages", anthropic_body(stream=True, **thinking)
        )
        self.assertEqual(status, 200, payload)
        events = response_events(payload)
        delta = next(event for event in events if event["type"] == "message_delta")
        self.assertEqual(
            delta["usage"]["output_tokens_details"], {"thinking_tokens": expected}
        )
        # message_start reports no output yet, and no breakdown of it.
        self.assertNotIn("output_tokens_details", events[0]["message"]["usage"])


class AnthropicWebSearchTests(HarnessTestCase):
    """The web_search server tool: the search Splash runs itself, mapped onto
    the built-in loop, and dropped rather than refused where the server's
    switch is off."""

    def engine(self, searches):
        def search(query, limit, deadline=None):
            searches.append(query)
            return [{"title": "T", "url": "https://example.com/1", "snippet": "s"}]

        return web_search.Engine("bing", "Bing", search)

    def body(self, **extra):
        return anthropic_body(
            tools=[
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": 5,
                }
            ],
            max_tokens=64,
            **extra,
        )

    def test_the_server_tool_runs_the_builtin_search(self):
        searches = []
        runtime = FakeRuntime(Plan([[29]]), Plan([[4]]))
        tokenizer = FakeTokenizer()
        harness = self.harness(runtime, tokenizer=tokenizer, web_search=True)
        with mock.patch.object(web_search, "ENGINES", (self.engine(searches),)):
            status, _, payload = harness.request("POST", "/v1/messages", self.body())
        self.assertEqual(status, 200, payload)
        message = json.loads(payload)
        answer = "".join(
            block["text"]
            for block in message["content"]
            if block.get("type") == "text"
        )
        self.assertIn("plain answer", answer)
        self.assertFalse(
            any(block.get("type") == "tool_use" for block in message["content"]),
            "the server ran the call itself; it is not the client's",
        )
        self.assertEqual(len(runtime.calls), 2)
        self.assertEqual(searches, ["weather in Paris"])
        # The built-in joined the prompt; the server tool itself never
        # reached the model as a function of it.
        tools = tokenizer.templates[-1][1].get("tools") or []
        self.assertEqual([tool["function"]["name"] for tool in tools], ["web_search"])

    def test_the_server_tool_streams(self):
        searches = []
        runtime = FakeRuntime(Plan([[29]]), Plan([[4]]))
        tokenizer = FakeTokenizer()
        harness = self.harness(runtime, tokenizer=tokenizer, web_search=True)
        with mock.patch.object(web_search, "ENGINES", (self.engine(searches),)):
            status, _, payload = harness.request(
                "POST", "/v1/messages", self.body(stream=True)
            )
        self.assertEqual(status, 200, payload)
        text = payload.decode()
        self.assertIn("plain answer", text)
        self.assertIn("message_stop", text)
        self.assertEqual(len(runtime.calls), 2)
        self.assertEqual(searches, ["weather in Paris"])

    def test_the_server_tool_is_dropped_when_search_is_off(self):
        runtime = FakeRuntime(Plan([[4]]))
        tokenizer = FakeTokenizer()
        harness = self.harness(runtime, tokenizer=tokenizer)
        status, _, payload = harness.request("POST", "/v1/messages", self.body())
        self.assertEqual(status, 200, payload)
        tools = tokenizer.templates[-1][1].get("tools") or []
        self.assertEqual(tools, [])
        self.assertEqual(len(runtime.calls), 1)


if __name__ == "__main__":
    unittest.main()
