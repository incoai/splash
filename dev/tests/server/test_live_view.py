import http.client
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from dev.tests.server_fixtures import FakeRuntime, Harness
from server.adapter_files import read_adapter
from server.live_view import LiveView

GOLDEN = Path(__file__).parents[1] / "engine" / "status_golden.json"


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def status(*requests, lanes=2):
    return {
        "ready": True,
        "memory_plan": {"budget": {"maximum_batch_width": lanes}},
        "kv": {"block_tokens": 32},
        "active_requests": [
            {
                "id": key,
                "phase": phase,
                "prompt_tokens": 640,
                "prompt_processed": processed,
                "generated_tokens": generated,
                "max_new_tokens": 100,
                "age_ms": 0,
            }
            for key, phase, processed, generated in requests
        ],
    }


class LiveViewTests(unittest.TestCase):
    def view(self, *documents):
        self.clock = Clock()
        self.documents = list(documents)
        self.asked = 0

        def answer():
            self.asked += 1
            return (
                self.documents.pop(0) if len(self.documents) > 1 else self.documents[0]
            )

        return LiveView(answer, clock=self.clock)

    def test_viewers_within_the_interval_share_one_status(self):
        view = self.view(status())
        first = view.snapshot()
        self.clock.now += 0.1
        self.assertIs(view.snapshot(), first)
        self.assertEqual(self.asked, 1)
        self.clock.now += 0.2
        view.snapshot()
        self.assertEqual(self.asked, 2)

    def test_a_request_keeps_its_lane_and_one_that_arrives_takes_the_free_lane(self):
        view = self.view(
            status((1, "prefill", 320, 0)),
            status((1, "decode", 640, 5), (2, "prefill", 0, 0)),
            status((2, "decode", 640, 1), (3, "prefill", 0, 0)),
        )
        lanes = []
        for _ in range(3):
            payload = view.snapshot()
            lanes.append({entry["id"]: entry["lane"] for entry in payload["requests"]})
            self.clock.now += 1
        self.assertEqual(lanes, [{1: 0}, {1: 0, 2: 1}, {2: 1, 3: 0}])

    def test_a_request_not_yet_admitted_holds_no_lane_while_one_is_free(self):
        payload = self.view(
            status(
                (1, "queued", 0, 0),
                (2, "waiting_resources", 0, 0),
                (3, "waiting_prefix", 0, 0),
                (4, "prefill", 0, 0),
                lanes=4,
            )
        ).snapshot()
        self.assertEqual(
            {entry["id"]: entry["lane"] for entry in payload["requests"]},
            {1: None, 2: None, 3: None, 4: 0},
        )

    def test_each_request_carries_its_role_and_whether_it_decodes(self):
        payload = self.view(
            status(
                (1, "queued", 0, 0),
                (2, "prefill", 0, 0),
                (3, "decode", 640, 1),
                (4, "waiting_mask", 640, 1),
            )
        ).snapshot()
        self.assertEqual(
            [(entry["role"], entry["decoding"]) for entry in payload["requests"]],
            [
                ("awaiting", False),
                ("prefill", False),
                ("decode", True),
                ("waiting", True),
            ],
        )

    def test_more_admitted_requests_than_lanes_wait_for_one(self):
        payload = self.view(
            status((1, "prefill", 0, 0), (2, "decode", 640, 1), (3, "decode", 640, 1))
        ).snapshot()
        self.assertEqual(
            {entry["id"]: entry["lane"] for entry in payload["requests"]},
            {1: 0, 2: 1, 3: None},
        )

    def test_a_phase_change_ends_one_segment_and_starts_the_next_between_snapshots(
        self,
    ):
        view = self.view(
            status((1, "prefill", 320, 0)),
            status((1, "prefill", 640, 0)),
            status((1, "decode", 640, 8)),
        )
        for _ in range(3):
            payload = view.snapshot()
            self.clock.now += 1
        self.assertEqual(
            [(s["role"], s["start"], s["end"]) for s in payload["timeline"]],
            [("prefill", 100.0, 101.0), ("decode", 101.0, 102.0)],
        )

    def test_each_segment_counts_the_tokens_it_processed(self):
        view = self.view(
            status((1, "prefill", 320, 0)),
            status((1, "prefill", 640, 0)),
            status((1, "decode", 640, 8)),
            status((1, "decode", 640, 30)),
        )
        for _ in range(4):
            payload = view.snapshot()
            self.clock.now += 1
        self.assertEqual(
            [
                (
                    s["role"],
                    s["prompt_from"],
                    s["prompt_to"],
                    s["generated_from"],
                    s["generated_to"],
                )
                for s in payload["timeline"]
            ],
            [("prefill", 0, 640, 0, 0), ("decode", 640, 640, 0, 30)],
        )

    def test_a_request_first_seen_is_dated_by_its_age(self):
        document = status((1, "decode", 640, 3))
        document["active_requests"][0]["age_ms"] = 1500
        payload = self.view(document).snapshot()
        self.assertEqual(payload["timeline"][0]["start"], 98.5)

    def test_a_request_that_leaves_is_finished_and_frees_its_lane(self):
        view = self.view(
            status((1, "decode", 640, 40), (2, "decode", 640, 3)),
            status((2, "decode", 640, 9)),
            status((2, "decode", 640, 12), (3, "prefill", 0, 0)),
        )
        for _ in range(3):
            payload = view.snapshot()
            self.clock.now += 1
        self.assertEqual(
            [(entry["id"], entry["generated_tokens"]) for entry in payload["finished"]],
            [(1, 40)],
        )
        self.assertEqual(payload["finished"][0]["ended_at"], 101.0)
        self.assertEqual(
            {entry["id"]: entry["lane"] for entry in payload["requests"]}, {2: 1, 3: 0}
        )

    def test_a_lane_given_up_between_snapshots_is_not_drawn_twice(self):
        view = self.view(
            status((1, "decode", 640, 40), (2, "queued", 0, 0), lanes=1),
            status((2, "prefill", 320, 0), lanes=1),
        )
        view.snapshot()
        self.clock.now += 1
        segments = view.snapshot()["timeline"]
        self.assertEqual(
            [(s["id"], s["start"], s["end"]) for s in segments],
            [(1, 100.0, 100.0), (2, 100.0, 101.0)],
        )

    def test_segments_older_than_the_window_are_dropped(self):
        view = self.view(status((1, "decode", 640, 1)), status())
        view.snapshot()
        self.clock.now += 1
        self.assertEqual(len(view.snapshot()["timeline"]), 1)
        self.clock.now += 61
        self.assertEqual(view.snapshot()["timeline"], [])

    def counters(self, gpu=0, ane=0, computed=0, reused=0, drafted=0, accepted=0):
        document = status()
        document["model_timing"] = {"prefill": {"total_gpu_ms": gpu}, "decode": {}}
        document["ane_ffn"] = {"ane_ms": ane}
        document["metrics"] = {
            "prefill_input_tokens": computed,
            "decode_output_tokens": computed // 2,
            "drafted_tokens": drafted,
            "accepted_draft_tokens": accepted,
        }
        document["cache"] = {"reused_tokens": reused}
        return document

    def test_counters_become_rates_between_samples_a_second_apart(self):
        view = self.view(
            self.counters(),
            self.counters(gpu=500, ane=100, computed=40, reused=60),
            self.counters(gpu=900, ane=100, computed=40, reused=60, drafted=8),
            self.counters(
                gpu=2000, ane=300, computed=100, reused=160, drafted=10, accepted=4
            ),
        )
        self.assertEqual(view.snapshot()["rates"]["series"], [])
        self.clock.now += 2.0
        (point,) = view.snapshot()["rates"]["series"]
        self.assertEqual(point["start"], 100.0)
        self.assertEqual(point["end"], 102.0)
        self.assertAlmostEqual(point["gpu_prefill"], 0.25)
        self.assertAlmostEqual(point["ane"], 0.05)
        self.assertAlmostEqual(point["reused"], 30.0)
        self.assertAlmostEqual(point["generated"], 10.0)
        # A snapshot less than a second after the last sample is not a new point.
        self.clock.now += 0.5
        self.assertEqual(len(view.snapshot()["rates"]["series"]), 1)
        self.clock.now += 0.5
        rates = view.snapshot()["rates"]
        self.assertEqual(len(rates["series"]), 2)
        self.assertAlmostEqual(rates["series"][1]["gpu_prefill"], 1.5)
        self.assertEqual(rates["totals"]["seconds"], 3.0)
        self.assertEqual(rates["totals"]["reused"], 160)
        self.assertEqual(rates["totals"]["accepted"], 4)

    def test_rates_keep_one_window_and_start_again_when_the_engine_does(self):
        view = self.view(*(self.counters(gpu=1000 * step) for step in range(100)))
        for _ in range(80):
            view.snapshot()
            self.clock.now += 1.0
        series = view.snapshot()["rates"]["series"]
        self.assertLessEqual(series[0]["start"], self.clock.now - 60.0)
        self.assertGreater(series[1]["start"], self.clock.now - 60.0)
        self.documents = [self.counters(gpu=5)]
        self.clock.now += 1.0
        rates = view.snapshot()["rates"]
        self.assertEqual(rates, {"series": [], "totals": {}})

    def gpu_status(self, *requests, prompt=0, decode=0, chunks=0, steps=0):
        document = status(*requests)
        document["model_timing"] = {
            "prefill": {"total_gpu_ms": prompt},
            "decode": {"total_gpu_ms": decode},
        }
        document["scheduler"] = {"prefill_units": chunks, "decode_batches": steps}
        return document

    def test_each_snapshot_records_the_gpus_work_and_whose_prompt_it_served(self):
        view = self.view(
            self.gpu_status((1, "decode", 640, 10), (2, "prefill", 100, 0)),
            self.gpu_status(
                (1, "decode", 640, 12),
                (2, "prefill", 300, 0),
                prompt=400,
                decode=60,
                chunks=1,
                steps=2,
            ),
        )
        self.assertEqual(view.snapshot()["gpu_track"], [])
        self.clock.now += 0.5
        (gpu_slice,) = view.snapshot()["gpu_track"]
        self.assertEqual(
            gpu_slice,
            {
                "start": 100.0,
                "end": 100.5,
                "prompts": [2],
                "prompt_ms": 400,
                "decode_ms": 60,
                "chunks": 1,
                "steps": 2,
            },
        )

    def test_the_gpu_track_keeps_one_window_and_starts_again_when_the_engine_does(
        self,
    ):
        view = self.view(*(self.gpu_status(decode=100 * step) for step in range(100)))
        for _ in range(80):
            view.snapshot()
            self.clock.now += 1.0
        track = view.snapshot()["gpu_track"]
        self.assertGreaterEqual(track[0]["end"], self.clock.now - 60.0)
        self.assertLess(track[0]["start"], self.clock.now - 60.0 + 1.0)
        self.documents = [self.gpu_status(decode=5)]
        self.clock.now += 1.0
        self.assertEqual(view.snapshot()["gpu_track"], [])

    def test_a_decoding_request_has_its_speed_and_how_far_its_limit_is(self):
        view = self.view(
            status((1, "decode", 640, 10)),
            status((1, "decode", 640, 30)),
        )
        self.assertNotIn("tokens_per_second", view.snapshot()["requests"][0])
        self.clock.now += 2.0
        (request,) = view.snapshot()["requests"]
        self.assertAlmostEqual(request["tokens_per_second"], 10.0)
        self.assertAlmostEqual(request["limit_in_s"], 7.0)

    def test_passes_count_once_for_each_request_in_them(self):
        before, after = self.counters(), self.counters()
        before["scheduler"] = {"decode_batches_by_width": {"b1": 1, "b2": 1}}
        after["scheduler"] = {"decode_batches_by_width": {"b1": 4, "b2": 3}}
        view = self.view(before, after)
        view.snapshot()
        self.clock.now += 1.0
        payload = view.snapshot()
        # Three passes of one and two of two: seven passes of a request.
        self.assertEqual(payload["rates"]["totals"]["lane_passes"], 7)
        # The widths count over the window, not since the engine started.
        self.assertEqual(payload["batch_widths"], {1: 3, 2: 2})

    def test_batch_widths_wait_for_a_second_sample(self):
        before = self.counters()
        before["scheduler"] = {"decode_batches_by_width": {"b1": 5}}
        self.assertEqual(self.view(before).snapshot()["batch_widths"], {})

    def test_page_estimates_count_tokens_in_blocks(self):
        entry = self.view(status((1, "prefill", 100, 0))).snapshot()["requests"][0]
        self.assertEqual(entry["pages_estimate"], 4)
        self.assertEqual(entry["pages_needed_estimate"], 20)

    def test_the_engines_golden_status_fills_every_section(self):
        golden = json.loads(GOLDEN.read_text())
        payload = self.view(golden).snapshot()
        budget = golden["memory_plan"]["budget"]
        self.assertEqual(payload["lanes"], budget["maximum_batch_width"])
        self.assertEqual(payload["model"], golden["memory_plan"]["model"]["model_name"])
        self.assertEqual(
            [(entry["id"], entry["phase"]) for entry in payload["requests"]],
            [(entry["id"], entry["phase"]) for entry in golden["active_requests"]],
        )
        self.assertEqual(
            payload["memory"]["target_weights_bytes"], budget["target_weights_bytes"]
        )
        self.assertEqual(
            payload["kv"]["allocated_bytes"], golden["kv"]["allocated_bytes"]
        )
        self.assertEqual(payload["kv"]["extent_pages"], budget["kv_extent_pages"])
        self.assertEqual(payload["kv"]["pages_cache"], golden["kv"]["pages_cache"])
        self.assertEqual(payload["ssd"]["kv_restores"], golden["disk"]["kv_restores"])
        self.assertEqual(
            payload["ssd"]["spilled_bytes"],
            golden["kv_spill"]["pages"]["spilled_bytes"],
        )
        self.assertEqual(
            payload["scheduler"]["waiting_prefix"],
            golden["scheduler"]["waiting_prefix"],
        )
        json.dumps(payload)

    def test_the_golden_status_gives_latency_parts_and_pauses(self):
        golden = json.loads(GOLDEN.read_text())
        payload = self.view(golden).snapshot()
        metrics = golden["metrics"]
        self.assertEqual(
            payload["metrics"]["ttft_parts"]["own_prefill"]["total"],
            metrics["ttft_parts_ms"]["own_prefill"]["total"],
        )
        self.assertEqual(
            payload["metrics"]["decode_gaps"]["prefill_unit"],
            metrics["decode_gap_causes"]["prefill_unit"],
        )
        self.assertEqual(
            payload["scheduler"]["decode_gap_target_ms"],
            golden["scheduler"]["decode_gap_target_ms"],
        )
        self.assertEqual(
            payload["reuse_ends"]["prefix_end"],
            golden["cache"]["reuse_ends"]["prefix_end"],
        )
        health = payload["health"]
        self.assertEqual(health["timed_out"], golden["requests"]["timed_out"])
        self.assertEqual(health["gpu_share_percent"], golden["gpu_share"]["percent"])
        self.assertEqual(health["weights_restore_failures"], 1)
        self.assertEqual(health["ssd_writes_gated"], golden["disk"]["writes_gated"])
        self.assertTrue(health["metal_healthy"])
        # The causes' sum beside them is no cause.
        self.assertNotIn("prefill_ms", payload["metrics"]["decode_gaps"])
        self.assertEqual(payload["ane"]["state"], golden["ane_ffn"]["state"])
        self.assertEqual(payload["ane"]["share"], golden["ane_ffn"]["share"])
        self.assertEqual(payload["ane"]["ane_ms"], golden["ane_ffn"]["ane_ms"])

    def test_the_golden_status_gives_the_governors_room_and_why_requests_wait(self):
        golden = json.loads(GOLDEN.read_text())
        payload = self.view(golden).snapshot()
        governor, source = payload["governor"], golden["memory_governor"]
        for field in ("denied_reservations", "limit_bytes", "headroom_bytes", "host_headroom_bytes"):
            self.assertEqual(governor[field], source[field])
        self.assertEqual(governor["host_measured"], source["host_measurement_valid"])
        self.assertEqual(governor["claims_waiting"], source["claims"]["waiting"])
        admission = golden["admission"]
        self.assertEqual(payload["admission"]["held_behind_refusal"], admission["held_behind_refusal"])
        self.assertEqual(payload["admission"]["draining"], admission["draining"])

    def test_an_adapter_stays_in_the_targets_weights_as_the_plan_counts_it(self):
        golden = json.loads(GOLDEN.read_text())
        target = golden["memory_plan"]["budget"]["target_weights_bytes"]
        view = self.view(golden)
        view.adapter = {"name": "owner/adapter", "file_bytes": 1024}
        payload = view.snapshot()
        self.assertEqual(payload["memory"]["target_weights_bytes"], target)
        self.assertEqual(payload["adapter"]["name"], "owner/adapter")

    def test_a_status_without_its_sections_draws_as_empty(self):
        payload = self.view({"ready": False}).snapshot()
        self.assertFalse(payload["ready"])
        self.assertEqual(payload["requests"], [])
        self.assertEqual(payload["lanes"], 0)
        self.assertIsNone(payload["health"]["gpu_share_percent"])
        self.assertEqual(payload["kv"]["pages_allocated"], 0)
        self.assertEqual(payload["ssd"]["limit_bytes"], 0)


def safetensors(path, tensors):
    header = json.dumps(
        {
            name: {"dtype": "F32", "shape": shape, "data_offsets": [0, 0]}
            for name, shape in tensors.items()
        }
        | {"__metadata__": {"format": "pt"}}
    ).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header)


class AdapterTests(unittest.TestCase):
    def folder(self, *parts):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        folder = root.joinpath(*parts)
        folder.mkdir(parents=True)
        return folder

    def test_an_adapters_files_give_its_rank_targets_and_size(self):
        folder = self.folder("my-adapter")
        (folder / "adapter_config.json").write_text(
            json.dumps(
                {
                    "r": 16,
                    "lora_alpha": 32,
                    "target_modules": ["v_proj", "q_proj"],
                    "base_model_name_or_path": "owner/base",
                }
            )
        )
        safetensors(
            folder / "adapter_model.safetensors",
            {"a.lora_A.weight": [16, 4096], "a.lora_B.weight": [4096, 16]},
        )
        adapter = read_adapter(folder)
        self.assertEqual(adapter["name"], "my-adapter")
        self.assertEqual((adapter["rank"], adapter["alpha"]), (16, 32))
        self.assertEqual(adapter["targets"], ["q_proj", "v_proj"])
        self.assertEqual(adapter["base_model"], "owner/base")
        self.assertEqual(
            adapter["file_bytes"], (folder / "adapter_model.safetensors").stat().st_size
        )

    def test_an_adapter_from_the_hub_cache_is_named_by_its_repository(self):
        cached = self.folder("models--owner--adapter", "snapshots", "abc")
        (cached / "adapter_config.json").write_text('{"r": 8}')
        safetensors(cached / "adapter_model.safetensors", {})
        linked = self.folder("assembly", "lora")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (linked / name).symlink_to(cached / name)
        self.assertEqual(read_adapter(linked)["name"], "owner/adapter")

    def test_no_adapter_or_an_unreadable_one_is_none(self):
        folder = self.folder("lora")
        self.assertIsNone(read_adapter(folder))
        (folder / "adapter_config.json").write_text("not json")
        (folder / "adapter_model.safetensors").write_bytes(b"")
        self.assertIsNone(read_adapter(folder))


class LivePageTests(unittest.TestCase):
    def harness(self, **options):
        harness = Harness(FakeRuntime(), **options)
        self.addCleanup(harness.close)
        return harness

    def test_the_page_and_its_data_are_served(self):
        harness = self.harness()
        answered, kind, page = harness.request("GET", "/live")
        self.assertEqual((answered, kind), (200, "text/html; charset=utf-8"))
        self.assertIn(b"live.json", page)
        payload = harness.get("/live.json")
        self.assertEqual(payload["model"], "test-model")
        for section in ("requests", "timeline", "memory", "kv", "ssd", "scheduler"):
            self.assertIn(section, payload)

    def test_the_data_needs_the_api_key_and_the_page_does_not(self):
        harness = self.harness(api_key="test-server-key")
        self.assertEqual(harness.request("GET", "/live")[0], 200)
        self.assertEqual(harness.request("GET", "/live.json")[0], 401)
        connection = http.client.HTTPConnection(
            *harness.server.server_address, timeout=5
        )
        self.addCleanup(connection.close)
        connection.request(
            "GET", "/live.json", headers={"Authorization": "Bearer test-server-key"}
        )
        self.assertEqual(connection.getresponse().status, 200)

    def test_the_page_follows_the_web_ui_switch(self):
        harness = self.harness(webui=False)
        self.assertEqual(harness.request("GET", "/live")[0], 404)
        self.assertEqual(harness.request("GET", "/live.json")[0], 200)


if __name__ == "__main__":
    unittest.main()
