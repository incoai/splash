"""Compaction in Responses: when the input ends with a compaction_trigger, the
answer is one compaction item with a summary of the conversation. The model
reads that summary when a later request sends the item back."""

import json
from unittest import mock

from dev.tests.server_fixtures import (
    FakeConstraintFactory,
    FakeRuntime,
    FakeTokenizer,
    HarnessTestCase,
    Plan,
    response_events,
    responses_body,
)
from server import server as api

TRIGGER = {"type": "compaction_trigger"}
WEATHER = {
    "type": "function",
    "name": "weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}
CONVERSATION = [
    {"type": "message", "role": "user", "content": "How is Paris?"},
    {
        "type": "function_call",
        "call_id": "call_1",
        "name": "weather",
        "arguments": '{"city":"Paris"}',
    },
    {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
]
# FakeTokenizer's tokens for reasoning, its close and the text "answer\n".
REASONING, CLOSE, ANSWER = [1], [26], [27]


def summarized():
    return Plan([REASONING, CLOSE, ANSWER])


class ByteTokenizer(FakeTokenizer):
    """Renders the text of the messages, with one token for each byte."""

    def apply_chat_template(self, messages, **kwargs):
        texts = "".join(message["content"] for message in messages)
        return texts + super().apply_chat_template(messages, **kwargs)

    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode())}


class CompactionTests(HarnessTestCase):
    def post(self, harness, **fields):
        body = {"tools": [WEATHER], "reasoning": {"effort": "high"}, **fields}
        status, _, payload = harness.request(
            "POST", "/v1/responses", responses_body(**body)
        )
        return status, payload

    def compact(self, harness, conversation=CONVERSATION, **fields):
        return self.post(harness, input=[*conversation, TRIGGER], **fields)

    def test_only_the_request_for_a_summary_is_added_to_the_prompt(self):
        """The prefix cache then holds everything before that request. Tool
        calls are blocked as they are with tool_choice none."""
        tokenizer, factory = FakeTokenizer(), FakeConstraintFactory()
        harness = self.harness(
            FakeRuntime(summarized(), summarized()),
            tokenizer=tokenizer,
            constraint_factory=factory,
        )
        self.assertEqual(
            self.post(harness, input=CONVERSATION, tool_choice="none")[0], 200
        )
        self.assertEqual(self.compact(harness, tool_choice="auto")[0], 200)
        (turn, turn_options), *_, (compaction, options) = tokenizer.templates
        self.assertEqual(compaction[:-1], turn)
        self.assertEqual(compaction[-1]["role"], "user")
        self.assertIn("handoff summary of this conversation", compaction[-1]["content"])
        self.assertEqual(options, turn_options)
        turn_grammar, grammar = factory.grammars
        self.assertEqual(grammar, turn_grammar)

    def test_a_conversation_that_fills_the_context_is_refused(self):
        """Splash refuses it like any other prompt that is too long."""
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=ByteTokenizer(), max_context=16_384)
        question, call, output = CONVERSATION
        conversation = [question, call, {**output, "output": "x" * 20_000}]
        status, payload = self.compact(harness, conversation)
        self.assertEqual(status, 400)
        self.assertEqual(
            json.loads(payload)["error"]["code"], "context_length_exceeded"
        )
        self.assertEqual(runtime.requests, [])

    def test_the_answer_is_one_item_of_the_summary_without_the_reasoning(self):
        harness = self.harness(FakeRuntime(summarized(), summarized()))
        status, payload = self.compact(harness)
        response = json.loads(payload)
        self.assertEqual((status, response["status"]), (200, "completed"))
        item = {
            "id": f"cmp_{response['id'].removeprefix('resp_')}_0",
            "type": "compaction",
            "encrypted_content": "splash-summary:answer",
        }
        self.assertEqual(response["output"], [item])
        self.assertGreater(
            response["usage"]["output_tokens_details"]["reasoning_tokens"], 0
        )

        status, payload = self.compact(harness, stream=True)
        events = response_events(payload)
        self.assertEqual(
            [event["type"] for event in events],
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.output_item.done",
                "response.completed",
            ],
        )
        added, done, completed = events[2:]
        self.assertEqual(added["item"], {**done["item"], "encrypted_content": ""})
        self.assertEqual(done["item"]["encrypted_content"], "splash-summary:answer")
        self.assertEqual(completed["response"]["output"], [done["item"]])

    def test_a_stream_sends_data_events_until_the_summary_is_whole(self):
        """Data events reset the timeout of clients that ignore comments. The
        item itself is sent when the summary is complete."""
        plan = Plan([REASONING, CLOSE, ANSWER], delay=0.05)
        harness = self.harness(FakeRuntime(plan))
        with mock.patch.object(api, "SSE_KEEPALIVE_SECONDS", 0.01):
            _, payload = self.compact(harness, stream=True)
        self.assertNotIn(b": splash-keepalive", payload)
        kinds = [event["type"] for event in response_events(payload)]
        self.assertGreater(kinds.count("response.in_progress"), 1)
        self.assertEqual(
            kinds[-3:],
            [
                "response.output_item.added",
                "response.output_item.done",
                "response.completed",
            ],
        )

    def test_a_summary_the_token_limit_cut_is_not_returned(self):
        def cut():
            return Plan([REASONING, CLOSE, ANSWER], reason="length")

        harness = self.harness(FakeRuntime(cut(), cut()))
        _, payload = self.compact(harness)
        _, streamed = self.compact(harness, stream=True)
        events = response_events(streamed)
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertNotIn(
            "response.output_item.added", [event["type"] for event in events]
        )
        for response in (json.loads(payload), events[-1]["response"]):
            self.assertEqual(response["status"], "incomplete")
            self.assertEqual(response["output"], [])
            self.assertEqual(
                response["incomplete_details"], {"reason": "max_output_tokens"}
            )

    def test_an_empty_summary_fails_the_response(self):
        def empty():
            return Plan([REASONING, CLOSE])

        harness = self.harness(FakeRuntime(empty(), empty()))
        status, payload = self.compact(harness)
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(payload)["error"]["code"], "invalid_model_output")
        _, payload = self.compact(harness, stream=True)
        failed = response_events(payload)[-1]
        self.assertEqual(failed["type"], "response.failed")
        self.assertEqual(failed["response"]["error"]["code"], "invalid_model_output")
        self.assertEqual(failed["response"]["output"], [])

    def test_an_item_sent_back_reaches_the_model_as_its_summary(self):
        """The summary stays between the messages the client kept, both in a
        later turn and in the next compaction."""
        tokenizer = FakeTokenizer()
        harness = self.harness(
            FakeRuntime(*(summarized() for _ in range(3))), tokenizer=tokenizer
        )
        [item] = json.loads(self.compact(harness)[1])["output"]
        conversation = [
            {"type": "message", "role": "user", "content": "How is Paris?"},
            {"type": "message", "role": "assistant", "content": "Sunny."},
            item,
            {"type": "message", "role": "user", "content": "And Rome?"},
        ]
        for ending in ([], [TRIGGER]):
            with self.subTest(ending=ending):
                status, payload = self.post(harness, input=[*conversation, *ending])
                self.assertEqual(status, 200, payload)
                asked, told, summary, later, *_ = tokenizer.templates[-1][0]
                self.assertEqual(asked, {"role": "user", "content": "How is Paris?"})
                self.assertEqual(told, {"role": "assistant", "content": "Sunny."})
                self.assertEqual(later, {"role": "user", "content": "And Rome?"})
                self.assertEqual(summary["role"], "user")
                self.assertIn("replaced by the summary", summary["content"])
                self.assertTrue(summary["content"].endswith("\n\nanswer"))
                self.assertNotIn("splash-summary:", summary["content"])

    def test_a_trigger_alone_summarizes_the_response_it_continues(self):
        tokenizer = FakeTokenizer()
        harness = self.harness(
            FakeRuntime(summarized(), summarized()), tokenizer=tokenizer
        )
        previous = json.loads(self.post(harness, input=CONVERSATION)[1])
        status, payload = self.compact(harness, [], previous_response_id=previous["id"])
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            [message["role"] for message in tokenizer.templates[-1][0]],
            ["user", "assistant", "tool", "assistant", "user"],
        )

    def test_a_stored_summary_replaces_the_conversation_it_continues(self):
        tokenizer = FakeTokenizer()
        cut = Plan([REASONING, CLOSE, ANSWER], reason="length")
        harness = self.harness(
            FakeRuntime(summarized(), summarized(), cut, summarized()),
            tokenizer=tokenizer,
        )
        for replaced in (True, False):
            with self.subTest(replaced=replaced):
                previous = json.loads(self.compact(harness)[1])
                status, _ = self.post(
                    harness, input="And Rome?", previous_response_id=previous["id"]
                )
                self.assertEqual(status, 200)
                roles = [message["role"] for message in tokenizer.templates[-1][0]]
                # After a summary that was cut off, the conversation stays.
                self.assertEqual(
                    roles,
                    ["user", "user"]
                    if replaced
                    else ["user", "assistant", "tool", "user"],
                )

    def test_the_response_format_and_stop_strings_are_ignored(self):
        text_format = {
            "type": "json_schema",
            "name": "answer",
            "schema": {"type": "object", "properties": {"x": {"type": "integer"}}},
        }
        harness = self.harness(FakeRuntime(summarized()))
        status, payload = self.compact(
            harness, text={"format": text_format}, stop=["ns"]
        )
        self.assertEqual(status, 200, payload)
        [item] = json.loads(payload)["output"]
        self.assertEqual(item["encrypted_content"], "splash-summary:answer")

    def test_input_that_cannot_be_compacted_or_read_is_refused(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        foreign = "only the server that made it can read it"
        cases = (
            ([TRIGGER], "input must be a non-empty string or array", None),
            ([TRIGGER, *CONVERSATION], "compaction_trigger as the last item", None),
            *(
                (
                    [{"type": "compaction", "encrypted_content": content}],
                    foreign,
                    "invalid_encrypted_content",
                )
                for content in ("gAAAAABother-server", "", None)
            ),
        )
        for items, message, code in cases:
            with self.subTest(items=items):
                status, payload = self.post(harness, input=items)
                error = json.loads(payload)["error"]
                self.assertEqual(status, 400)
                self.assertIn(message, error["message"])
                if code is not None:
                    self.assertEqual(error["code"], code)
        self.assertEqual(runtime.requests, [])
