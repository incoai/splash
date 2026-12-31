"""Custom (freeform) Responses tools, such as Codex's apply_patch."""

import json

from dev.tests.server_fixtures import (
    FakeRuntime,
    FakeTokenizer,
    HarnessTestCase,
    Plan,
    function_tool,
    response_events,
    responses_body,
)
from server.dialects import responses as responses_dialect

PATCH = "*** Begin Patch\n*** Update File: notes.txt\n-a\n+b\n*** End Patch"
GRAMMAR = 'start: begin_patch hunk+ end_patch\nbegin_patch: "*** Begin Patch" LF\n'
APPLY_PATCH = {
    "type": "custom",
    "name": "apply_patch",
    "description": "Edit files. This is a FREEFORM tool.",
    "format": {"type": "grammar", "syntax": "lark", "definition": GRAMMAR},
}
EXEC = {
    "type": "function",
    "name": "exec_command",
    "parameters": {
        "type": "object",
        "properties": {"cmd": {"type": "string"}},
        "required": ["cmd"],
    },
}
CALL_TOKEN = 40


class PatchTokenizer(FakeTokenizer):
    """Its token CALL_TOKEN calls apply_patch with PATCH."""

    def __init__(self):
        super().__init__()
        self.fragments[CALL_TOKEN] = (
            "<tool_call>\n<function=apply_patch>\n<parameter=input>\n"
            f"{PATCH}\n</parameter>\n</function>\n</tool_call>\n"
        )


class NamespacedPatchTokenizer(FakeTokenizer):
    """Its token CALL_TOKEN calls functions__apply_patch with PATCH."""

    def __init__(self):
        super().__init__()
        self.fragments[CALL_TOKEN] = (
            "<tool_call>\n<function=functions__apply_patch>\n<parameter=input>\n"
            f"{PATCH}\n</parameter>\n</function>\n</tool_call>\n"
        )


def declared(*tools):
    """An input whose additional_tools item declares `tools` as Codex sends it."""
    return [
        {
            "type": "additional_tools",
            "id": "at_1",
            "role": "developer",
            "tools": [
                {
                    "type": "namespace",
                    "name": "functions",
                    "description": "Tools in the functions namespace.",
                    "tools": list(tools),
                }
            ],
        },
        *responses_body()["input"],
    ]


class CustomToolTests(HarnessTestCase):
    def patching(self, *plans):
        return self.harness(
            FakeRuntime(*plans) if plans else FakeRuntime(Plan([[CALL_TOKEN]])),
            tokenizer=PatchTokenizer(),
        )

    def test_the_model_sees_a_function_of_one_string_described_by_its_grammar(self):
        body = responses_body(tools=[EXEC, APPLY_PATCH])
        chat, names = responses_dialect.to_chat_body(body, body["input"])
        function = chat["tools"][1]["function"]
        self.assertEqual(function["name"], "apply_patch")
        self.assertEqual(function["description"], APPLY_PATCH["description"])
        self.assertEqual(function["parameters"]["required"], ["input"])
        self.assertFalse(function["parameters"]["additionalProperties"])
        described = function["parameters"]["properties"]["input"]
        self.assertEqual(described["type"], "string")
        self.assertIn("lark grammar", described["description"])
        self.assertIn(GRAMMAR, described["description"])
        self.assertEqual(
            names,
            {
                "exec_command": (None, "exec_command", "function"),
                "apply_patch": (None, "apply_patch", "custom"),
            },
        )
        # A text format, or none, is described as raw text.
        body = responses_body(tools=[{"type": "custom", "name": "note"}])
        chat, _ = responses_dialect.to_chat_body(body, body["input"])
        self.assertEqual(
            chat["tools"][0]["function"]["parameters"]["properties"]["input"][
                "description"
            ],
            "The tool's input, as raw text.",
        )

    def test_a_tool_search_the_client_runs_offers_what_it_found(self):
        tokenizer = FakeTokenizer()
        tokenizer.fragments[CALL_TOKEN] = (
            "<tool_call>\n<function=tool_search>\n<parameter=query>\nrecords\n"
            "</parameter>\n</function>\n</tool_call>\n"
        )
        harness = self.harness(
            FakeRuntime(Plan([[CALL_TOKEN]]), Plan([[4]])), tokenizer=tokenizer
        )
        search = {"type": "tool_search", "execution": "client", "description": "Find."}
        body = responses_body(
            stream=True, tools=[search], reasoning={"effort": "none"}, store=False
        )
        _, _, payload = harness.request("POST", "/v1/responses", body)
        events = response_events(payload)
        self.assertFalse([e for e in events if "arguments" in e["type"]])
        call = events[-1]["response"]["output"][-1]
        self.assertEqual(
            (call["type"], call["execution"], call["arguments"]),
            ("tool_search_call", "client", {"query": "records"}),
        )
        found = {"type": "namespace", "name": "mcp", "tools": [EXEC]}
        result = {"type": "tool_search_output", "call_id": call["call_id"]}
        body["input"] += [call, {**result, "tools": [found]}]
        harness.post("/v1/responses", body)
        messages, options = tokenizer.templates[-1]
        self.assertEqual(
            messages[2]["content"], "Tools found: mcp__exec_command", messages
        )
        offered = [tool["function"]["name"] for tool in options["tools"]]
        self.assertEqual(offered, ["tool_search", "mcp__exec_command"])

    def test_a_compaction_keeps_tools_found_by_search(self):
        search = {"type": "tool_search", "execution": "client", "description": "Find."}
        catalog = declared(EXEC, APPLY_PATCH)[0]["tools"]
        changed = {**EXEC, "description": "Run a command in the workspace."}
        for stream in (False, True):
            with self.subTest(stream=stream):
                harness = self.harness(
                    FakeRuntime(Plan([[4]]), Plan([[CALL_TOKEN]])),
                    tokenizer=NamespacedPatchTokenizer(),
                )
                body = responses_body(tools=[search], reasoning={"effort": "none"})
                body["input"] += [
                    {
                        "type": "tool_search_call",
                        "call_id": "call_found",
                        "arguments": {"query": "edit files"},
                    },
                    {
                        "type": "tool_search_output",
                        "call_id": "call_found",
                        "tools": catalog,
                    },
                    {
                        "type": "tool_search_call",
                        "call_id": "call_empty",
                        "arguments": {"query": "nothing"},
                    },
                    {
                        "type": "tool_search_output",
                        "call_id": "call_empty",
                        "tools": [],
                    },
                    declared(changed)[0],
                    {"type": "compaction_trigger"},
                ]
                status, _, payload = harness.request(
                    "POST", "/v1/responses", {**body, "stream": stream}
                )
                self.assertEqual(status, 200, payload)
                compacted = (
                    response_events(payload)[-1]["response"]
                    if stream
                    else json.loads(payload)
                )
                self.assertEqual(compacted["status"], "completed")
                self.assertEqual(
                    [item["type"] for item in compacted["output"]], ["compaction"]
                )
                _, before = harness.tokenizer.templates[-1]
                continued = harness.responses(
                    input="Continue editing.",
                    tools=[search],
                    reasoning={"effort": "none"},
                    previous_response_id=compacted["id"],
                    tool_choice={
                        "type": "custom",
                        "namespace": "functions",
                        "name": "apply_patch",
                    },
                )
                messages, after = harness.tokenizer.templates[-1]
                self.assertEqual(after["tools"], before["tools"])
                self.assertFalse(any(m.get("role") == "tool" for m in messages))
                [call] = continued["output"]
                self.assertEqual(
                    (call["type"], call["namespace"], call["name"], call["input"]),
                    ("custom_tool_call", "functions", "apply_patch", PATCH),
                )

    def test_a_streamed_call_is_a_custom_tool_call_item(self):
        harness = self.patching()
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            responses_body(
                stream=True, tools=[EXEC, APPLY_PATCH], reasoning={"effort": "none"}
            ),
        )
        self.assertEqual(status, 200, payload)
        events = response_events(payload)
        kinds = [event["type"] for event in events]
        self.assertNotIn("response.function_call_arguments.delta", kinds)
        self.assertNotIn("response.function_call_arguments.done", kinds)
        added = next(
            event
            for event in events
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "custom_tool_call"
        )
        self.assertEqual(added["item"]["input"], "")
        self.assertEqual(added["item"]["status"], "in_progress")
        delta = kinds.index("response.custom_tool_call_input.delta")
        done = kinds.index("response.custom_tool_call_input.done")
        item_done = next(
            index
            for index, event in enumerate(events)
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "custom_tool_call"
        )
        self.assertLess(events.index(added), delta)
        self.assertLess(delta, done)
        self.assertLess(done, item_done)
        item = events[item_done]["item"]
        self.assertEqual(
            {key: item[key] for key in ("type", "name", "input", "status")},
            {
                "type": "custom_tool_call",
                "name": "apply_patch",
                "input": PATCH,
                "status": "completed",
            },
        )
        self.assertTrue(item["id"].startswith("ctc_"))
        self.assertTrue(item["call_id"])
        for index in (delta, done):
            self.assertEqual(events[index]["item_id"], item["id"])
            self.assertEqual(events[index]["output_index"], added["output_index"])
        self.assertEqual(events[delta]["delta"], PATCH)
        self.assertEqual(events[done]["input"], PATCH)
        completed = events[-1]["response"]
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual(completed["output"], [item])
        self.assertFalse(completed["end_turn"])
        self.assertEqual(
            [event["sequence_number"] for event in events], list(range(len(events)))
        )

    def test_a_stored_custom_call_continues_by_previous_response_id(self):
        harness = self.patching(Plan([[CALL_TOKEN]]), Plan([[4]]))
        first = harness.responses(tools=[APPLY_PATCH], reasoning={"effort": "none"})
        call = first["output"][-1]
        payload = harness.post(
            "/v1/responses",
            {
                "model": "test-model",
                "previous_response_id": first["id"],
                "tools": [APPLY_PATCH],
                "input": [
                    {
                        "type": "custom_tool_call_output",
                        "call_id": call["call_id"],
                        "output": "Done",
                    }
                ],
            },
        )
        self.assertEqual(payload["status"], "completed")
        [stored] = harness.tokenizer.templates[-1][0][-2]["tool_calls"]
        self.assertEqual(stored["id"], call["call_id"])
        self.assertEqual(
            stored["function"], {"name": "apply_patch", "arguments": {"input": PATCH}}
        )

    def test_an_additional_tools_item_offers_its_tools(self):
        harness = self.harness(
            FakeRuntime(Plan([[CALL_TOKEN]]), Plan([[4]])),
            tokenizer=NamespacedPatchTokenizer(),
        )
        body = responses_body(
            tools=[], input=declared(EXEC, APPLY_PATCH), reasoning={"effort": "none"}
        )
        payload = harness.post("/v1/responses", body)
        messages, template = harness.tokenizer.templates[-1]
        self.assertEqual(
            [tool["function"]["name"] for tool in template["tools"]],
            ["functions__exec_command", "functions__apply_patch"],
        )
        self.assertEqual(messages[-1]["role"], "user")
        [call] = payload["output"]
        self.assertEqual(
            (call["type"], call["namespace"], call["name"], call["input"]),
            ("custom_tool_call", "functions", "apply_patch", PATCH),
        )
        # The call and its output come back with the declaration as history.
        body["input"] = [
            *body["input"],
            call,
            {
                "type": "custom_tool_call_output",
                "call_id": call["call_id"],
                "output": "Done",
            },
        ]
        harness.post("/v1/responses", body)
        messages, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            messages[-2]["tool_calls"][0]["function"],
            {"name": "functions__apply_patch", "arguments": {"input": PATCH}},
        )
        self.assertEqual(messages[-1]["role"], "tool")
        # An empty additional_tools item declares nothing and adds no system message.
        empty = responses_dialect.normalize_input(
            None,
            [
                {"type": "additional_tools", "role": "developer", "tools": []},
                {"type": "message", "role": "user", "content": "Hi"},
            ],
        )
        self.assertEqual(empty, ([{"role": "user", "content": "Hi"}], {}))

    def test_an_additional_tools_item_refuses_what_top_level_tools_refuse(self):
        harness = self.patching()
        for tools in (
            [{"type": "web_search"}],
            [{"type": "namespace", "name": "functions", "tools": [{"type": "mcp"}]}],
            "exec_command",
        ):
            with self.subTest(tools=tools):
                body = responses_body(input=declared(EXEC))
                body["input"][0]["tools"] = tools
                harness.post("/v1/responses", body, status=400)
        # A name one item declares twice is refused, as in a Chat list.
        body = responses_body(input=declared(EXEC, EXEC), tools=[])
        harness.post("/v1/responses", body, status=400)

    def test_a_changed_catalog_declares_its_tools_again(self):
        """By its last definition and kind; a renamed tool's old name stays declared."""
        harness = self.harness(
            FakeRuntime(Plan([[4]]), Plan([[4]]), Plan([[4]]), Plan([[CALL_TOKEN]])),
            tokenizer=NamespacedPatchTokenizer(),
        )
        body = responses_body(
            tools=[], input=declared(EXEC, APPLY_PATCH), reasoning={"effort": "none"}
        )
        changed = {
            **EXEC,
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "workdir": {"type": "string"},
                },
                "required": ["cmd"],
            },
        }
        patch_function = {
            "type": "function",
            "name": "apply_patch",
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
            },
        }
        run = {**changed, "name": "run"}
        for tool, catalog in (
            (None, [EXEC, APPLY_PATCH]),
            (changed, [changed, APPLY_PATCH]),
            (run, [changed, APPLY_PATCH, run]),
            (patch_function, [changed, patch_function, run]),
        ):
            if tool is not None:
                body["input"] += declared(tool)
            with self.subTest(tool=tool and tool["name"]):
                payload = harness.post("/v1/responses", body)
                # Each tool once, by its last definition, where it was first.
                _, template = harness.tokenizer.templates[-1]
                self.assertEqual(
                    template["tools"],
                    responses_dialect.to_chat_tools(declared(*catalog)[0]["tools"])[0],
                )
        [call] = payload["output"]
        self.assertEqual(
            (call["type"], call["namespace"], call["name"]),
            ("function_call", "functions", "apply_patch"),
        )
        self.assertEqual(json.loads(call["arguments"]), {"input": PATCH})
        # A tool the input declares again is the input's.
        harness = self.patching()
        body = responses_body(tools=[APPLY_PATCH], reasoning={"effort": "none"})
        body["input"].insert(
            0,
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [patch_function],
            },
        )
        [call] = harness.post("/v1/responses", body)["output"]
        self.assertEqual((call["type"], call["name"]), ("function_call", "apply_patch"))
        self.assertNotIn("namespace", call)

    def test_a_later_tool_cannot_take_another_tools_name(self):
        """Namespace `a`'s `b__c` and namespace `a__b`'s `c` both go by `a__b__c`."""
        runtime = FakeRuntime()
        harness = self.harness(runtime)

        def namespace(name, tool):
            return {
                "type": "namespace",
                "name": name,
                "tools": [{"type": "function", "name": tool}],
            }

        def item(*tools):
            return {
                "type": "additional_tools",
                "role": "developer",
                "tools": list(tools),
            }

        ask = responses_body()["input"]
        for earlier, later, alias in (
            (namespace("a__b", "c"), namespace("a", "b__c"), "a__b__c"),
            ({"type": "function", "name": "a__b"}, namespace("a", "b"), "a__b"),
        ):
            for body in (
                responses_body(tools=[earlier], input=[item(later), *ask]),
                responses_body(input=[item(earlier), item(later), *ask]),
            ):
                with self.subTest(body=body):
                    payload = harness.post("/v1/responses", body, status=400)
                    self.assertEqual(
                        payload["error"]["message"],
                        f"duplicate tool name: {alias}",
                    )
        # A function whose name is no tool name is refused before the names map it.
        for name in (["x"], {"a": 1}, 3):
            tools = [{"type": "function", "name": name}]
            for body in (
                responses_body(tools=tools),
                responses_body(input=[item(*tools), *ask]),
            ):
                with self.subTest(body=body):
                    payload = harness.post("/v1/responses", body, status=400)
                    self.assertIn("tool name must be", payload["error"]["message"])
        self.assertEqual(runtime.requests, [])

    def test_a_named_custom_tool_choice_names_its_function(self):
        body = responses_body(
            tools=[EXEC, APPLY_PATCH],
            tool_choice={"type": "custom", "name": "apply_patch"},
        )
        chat, _ = responses_dialect.to_chat_body(body, body["input"])
        self.assertEqual(
            chat["tool_choice"],
            function_tool("apply_patch"),
        )
        # A namespaced one names its alias.
        body = responses_body(
            tools=[],
            input=declared(EXEC, APPLY_PATCH),
            tool_choice={
                "type": "custom",
                "namespace": "functions",
                "name": "apply_patch",
            },
        )
        chat, _ = responses_dialect.to_chat_body(body, body["input"])
        self.assertEqual(
            chat["tool_choice"],
            function_tool("functions__apply_patch"),
        )
        harness = self.patching()
        listed = {"tools": [EXEC, APPLY_PATCH]}
        namespaced = {"tools": [], "input": declared(EXEC, APPLY_PATCH)}
        for offered, choice in (
            (listed, {"type": "custom", "name": "exec_command"}),
            (listed, {"type": "custom", "name": "missing"}),
            (listed, {"type": "function", "name": "apply_patch"}),
            (listed, {"type": "function", "name": "apply_patch", "namespace": "x"}),
            # A namespaced tool goes by its namespace and name, not its alias.
            (namespaced, {"type": "function", "name": "functions__exec_command"}),
        ):
            with self.subTest(choice=choice):
                harness.post(
                    "/v1/responses",
                    responses_body(**offered, tool_choice=choice),
                    status=400,
                )

    def test_invalid_custom_tools_are_refused(self):
        harness = self.patching()
        for tool in (
            {"type": "custom"},
            {"type": "custom", "name": "a<b"},
            {"type": "custom", "name": " padded"},
            {"type": "custom", "name": "x", "description": 3},
            {"type": "custom", "name": "x", "format": {"type": "regex"}},
            {"type": "custom", "name": "x", "format": {"type": "grammar"}},
            {"type": "custom", "name": "exec_command"},
        ):
            with self.subTest(tool=tool):
                harness.post(
                    "/v1/responses", responses_body(tools=[EXEC, tool]), status=400
                )
        for item in (
            {"type": "custom_tool_call", "call_id": "c", "name": "x"},
            {"type": "custom_tool_call", "call_id": "c", "input": "x"},
            {"type": "custom_tool_call_output", "output": "x"},
        ):
            with self.subTest(item=item):
                body = responses_body()
                body["input"].append(item)
                harness.post("/v1/responses", body, status=400)

    def test_custom_input_is_the_input_string_or_the_arguments_as_written(self):
        for arguments, expected in (
            ('{"input": "patch"}', "patch"),
            ('{"patch": "text"}', '{"patch": "text"}'),
            ('{"input": "a", "other": 1}', "a"),
            ('{"input": "cut', '{"input": "cut'),
            ("[1]", "[1]"),
        ):
            with self.subTest(arguments=arguments):
                self.assertEqual(responses_dialect.custom_input(arguments), expected)
