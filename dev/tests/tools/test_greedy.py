import json
import os
from unittest.mock import patch

from dev.benchmarks import greedy
from dev.tests import native_peer
from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase, chat_body


class GreedyTests(HarnessTestCase):
    def test_authenticated_chat(self):
        runtime = FakeRuntime()
        runtime.status_event = native_peer.status_event(
            identity={"kv": {"format": "int8"}}, verify_rows="auto"
        )
        harness = self.harness(runtime, api_key="private-key")
        with patch.dict(os.environ, SPLASH_API_KEY="private-key"):
            result = greedy.trace([chat_body()], 1, harness.server.server_address[1])
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual(result["identity"]["kv"]["format"], "int8")
        self.assertNotIn("private-key", json.dumps(result))
        self.assertNotIn("hello", json.dumps(result))

    def test_ordered_replay_compares_each_case_to_its_own_first_reply(self):
        sent = []

        def respond(port, body=None):
            if body is None:
                return {"identity": {"kv": {"format": "nvfp4"}}, "verify_rows": "all"}
            sent.append(body)
            number = len(sent)
            value = 4 if number == 7 else body["messages"][0]["content"]
            call = {
                "id": str(number),
                "function": {
                    "name": "record",
                    "arguments": json.dumps({"value": value}),
                },
            }
            return {
                "choices": [
                    {"message": {"tool_calls": [call]}, "finish_reason": "tool_calls"}
                ],
                "usage": {
                    "prompt_tokens_details": {"cached_tokens": 160 if number > 6 else 0}
                },
                "metrics": {"speculation": {"cycles": number}},
            }

        bodies = [
            {"messages": [{"role": "user", "content": i}], "stream": True}
            for i in [3, 97]
        ]
        with patch.object(greedy, "request", respond):
            result = greedy.trace(bodies, 2, 8000)
        self.assertEqual(
            [b["messages"] for b in sent], [b["messages"] for b in bodies] * 4
        )
        self.assertTrue(all(b["temperature"] == 0 and not b["stream"] for b in sent))
        salts = [b["cache_salt"] for b in sent]
        self.assertEqual(len(set(salts)), 5)
        self.assertEqual(len(set(salts[4:])), 1)
        rows = result["rows"]
        self.assertEqual([i for i, r in enumerate(rows) if r["difference"]], [6])
        self.assertEqual(
            rows[6]["difference"],
            {
                "field": "tool_calls[0].arguments",
                "character": 10,
                "first": "3",
                "current": "4",
            },
        )
        self.assertEqual(
            rows[6]["usage"]["prompt_tokens_details"]["cached_tokens"], 160
        )
        self.assertEqual(rows[6]["speculation"]["cycles"], 7)
        self.assertNotIn(salts[0], json.dumps(result))

    def test_tool_call_presence_differs_before_finish_reason(self):
        plain = {"finish_reason": "stop"}
        called = {"tool_calls[0].name": "record", "finish_reason": "tool_calls"}
        self.assertEqual(
            greedy.difference(plain, called),
            {"field": "tool_calls[0].name", "missing": "first"},
        )
        self.assertEqual(
            greedy.difference(called, plain),
            {"field": "tool_calls[0].name", "missing": "current"},
        )
        self.assertEqual(
            greedy.difference(plain, {"finish_reason": "length"})["field"],
            "finish_reason",
        )

    def test_prefix_and_missing_fields(self):
        self.assertEqual(
            greedy.difference({"content": "a"}, {"content": "a🙂"}),
            {"field": "content", "character": 1, "first": "", "current": "🙂"},
        )
        self.assertEqual(
            greedy.difference({}, {"new": "value"}),
            {"field": "new", "missing": "first"},
        )

    def test_empty_input_never_contacts_server(self):
        with patch.object(greedy, "request") as send, self.assertRaises(ValueError):
            greedy.trace([{}], 1, 8000)
        send.assert_not_called()
