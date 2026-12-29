import json
from dataclasses import replace

from dev.tests.server_fixtures import (
    FakeRuntime,
    HarnessTestCase,
    Plan,
    chat_body,
    make_job,
)
from server import backend as backend_api
from server import metrics as metrics_api
from server import protocol as wire
from server.chat_format import QWEN

# A Done's timing record, and the engine block responses and /requests
# render it as.
TIMING = wire.EngineTiming(
    prefill_start_tokens=1,
    prefilled_tokens=1,
    prefill_wall_micros=1_500,
    decode_wall_micros=2_500,
    decode_steps=2,
    suspensions=1,
    decode_suspensions=1,
    replay_tokens=4,
)
ENGINE = {
    "prefill_start_tokens": 1,
    "prefilled_tokens": 1,
    "prefill_wall_ms": 1.5,
    "decode_wall_ms": 2.5,
    "decode_steps": 2,
    "suspensions": 1,
    "decode_suspensions": 1,
    "replay_tokens": 4,
}


class RequestRecordsTests(HarnessTestCase):
    def test_requests_lists_a_completed_chat_with_its_engine_block(self):
        harness = self.harness(
            FakeRuntime(Plan(batches=[(3,), (4,)], engine_timing=TIMING))
        )

        _, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
        )
        response = json.loads(payload)
        status, _, listing = harness.request("GET", "/requests")

        self.assertEqual(status, 200, listing)
        [record] = json.loads(listing)["requests"]
        self.assertTrue(record["id"])
        self.assertEqual(response["id"], f"chatcmpl-{record['id']}")
        self.assertEqual(response["metrics"]["engine"], ENGINE)
        self.assertEqual(record["engine"], ENGINE)
        self.assertEqual(record["outcome"], "stop")
        usage = response["usage"]
        self.assertEqual(record["completion_tokens"], usage["completion_tokens"])
        self.assertEqual(
            record["output_tokens"],
            record["completion_tokens"] - record["reasoning_tokens"],
        )
        self.assertEqual(record["cached_tokens"], 1)
        latency = response["metrics"]["request_latency"]
        self.assertEqual(record["ttft_ms"], latency["ttft_ms"])
        self.assertEqual(record["wall_ms"], latency["wall_ms"])
        self.assertIsInstance(record["finished_unix_ms"], int)

    def test_a_chat_record_splits_its_completion_as_usage_does(self):
        # The fake vocabulary's </think> is token 26.
        plan = Plan([[1], [26], [27]])
        harness = self.harness(
            FakeRuntime(plan, plan), chat_format=replace(QWEN, think_end_id=26)
        )
        for stream in (False, True):
            harness.request("POST", "/v1/chat/completions", chat_body(stream=stream))
        records = json.loads(harness.request("GET", "/requests")[2])["requests"]
        self.assertEqual(
            [
                (r["completion_tokens"], r["reasoning_tokens"], r["output_tokens"])
                for r in records
            ],
            [(3, 1, 2)] * 2,
        )

    def test_a_record_leaves_the_split_open_until_the_reply_is_read(self):
        job = make_job()
        job.chat_format = QWEN
        result = backend_api.NativeResult("cancelled", 4, 3, 1.0, 2.0, 3.0)
        job.timing_record = backend_api.NativeBackend._timing_record(job, result)
        split = ("completion_tokens", "reasoning_tokens", "output_tokens")
        self.assertEqual([job.timing_record[key] for key in split], [3, None, None])
        job.count_reasoning(1)
        self.assertEqual([job.timing_record[key] for key in split], [3, 1, 2])

    def test_a_streamed_chat_carries_the_engine_block_in_its_usage_chunk(self):
        harness = self.harness(
            FakeRuntime(Plan(batches=[(3,), (4,)], engine_timing=TIMING))
        )

        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(
                stream=True,
                stream_options={"include_usage": True},
                reasoning_effort="none",
            ),
        )

        self.assertEqual(status, 200, payload)
        chunks = [
            json.loads(line[6:])
            for line in payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        [metrics] = [chunk["metrics"] for chunk in chunks if "metrics" in chunk]
        self.assertEqual(metrics["engine"], ENGINE)

    def test_a_failed_request_is_listed_with_an_all_zero_engine_block(self):
        harness = self.harness(FakeRuntime(Plan(error="broken")))

        harness.request("POST", "/v1/chat/completions", chat_body())
        status, _, listing = harness.request("GET", "/requests")

        self.assertEqual(status, 200, listing)
        [record] = json.loads(listing)["requests"]
        self.assertEqual(record["outcome"], "error")
        self.assertEqual(record["completion_tokens"], 0)
        self.assertIsNone(record["ttft_ms"])
        self.assertEqual(record["engine"], metrics_api.engine_dict(wire.EngineTiming()))

    def test_requests_since_keeps_records_finished_after_it(self):
        harness = self.harness()
        for finished in (100, 200, 300):
            harness.backend.request_records.append(
                {"id": str(finished), "finished_unix_ms": finished}
            )

        status, _, payload = harness.request("GET", "/requests?since=200")

        self.assertEqual(status, 200, payload)
        self.assertEqual(
            json.loads(payload)["requests"],
            [{"id": "300", "finished_unix_ms": 300}],
        )

    def test_requests_ring_keeps_the_newest_records_oldest_first(self):
        harness = self.harness()
        capacity = metrics_api.REQUEST_RECORDS_CAPACITY
        for finished in range(capacity + 1):
            harness.backend.request_records.append(
                {"id": str(finished), "finished_unix_ms": finished}
            )

        status, _, payload = harness.request("GET", "/requests")

        self.assertEqual(status, 200, payload)
        held = [
            record["finished_unix_ms"] for record in json.loads(payload)["requests"]
        ]
        self.assertEqual(held, list(range(1, capacity + 1)))

    def test_requests_rejects_a_malformed_since(self):
        harness = self.harness()
        for query in (
            "since=abc",
            "since=-1",
            "since=",
            "since=1.5",
            "since=1&since=2",
        ):
            with self.subTest(query=query):
                status, _, payload = harness.request("GET", f"/requests?{query}")
                self.assertEqual(status, 400, payload)

    def test_requests_requires_auth_when_configured(self):
        harness = self.harness(api_key="secret")

        status, _, _ = harness.request("GET", "/requests")
        authorized, _, payload = harness.request(
            "GET", "/requests", headers={"Authorization": "Bearer secret"}
        )

        self.assertEqual(status, 401)
        self.assertEqual(authorized, 200, payload)
        self.assertEqual(json.loads(payload), {"requests": []})

    def test_a_record_ring_refuses_no_capacity(self):
        with self.assertRaises(ValueError):
            metrics_api.RequestRecords(0)
