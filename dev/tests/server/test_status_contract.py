"""The engine's status document as the server reads it, and the routes
that report it: the probes, /status and /metrics."""

import json
import os
import re
import time
import unittest
from pathlib import Path
from unittest import mock

from dev.tests import native_peer
from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase
from server import backend as backend_api
from server import protocol as wire
from server import serve_options, supervision
from server.chat_format import FLINT, QWEN
from server.metrics import PROMETHEUS_SERIES, prometheus_metrics

# A representative status document, every section of it set, which
# runtime_status_test.cpp checks the engine writes.
GOLDEN = Path(__file__).parents[1] / "engine/status_golden.json"
# The server's sections of a stopped server's /status, which the app decodes.
TRANSPORT_GOLDEN = Path(__file__).with_name("status_transport_golden.json")
# The sections the server adds to the engine's document before it renders it.
SERVER_SECTIONS = {"capabilities", "transport", "frontend", "response_store"}
# Leaves of the engine's document that /metrics must export, each by a series
# of PROMETHEUS_SERIES.
REQUIRED_EXPORTS = (
    ("metrics", "decode_gap_ms", "max"),
    ("metrics", "decode_gap_ms", "p99"),
    ("metrics", "decode_gap_ms", "samples"),
    ("scheduler", "decode_gap_target_ms"),
    ("scheduler", "contended_prefill_ms", "max"),
    ("scheduler", "bound_cuts"),
    ("scheduler", "index_page_conflicts"),
    ("scheduler", "replans"),
    ("requests", "timed_out"),
    ("images", "pixels_requested"),
    ("memory_governor", "owed", "bytes"),
    ("memory_governor", "claims", "waiting"),
    ("streamed_experts", "shrinks"),
    ("streamed_experts", "regrows"),
    ("kv_spill", "requests", "converted"),
    ("loop", "tick_host_ms", "p99"),
    ("loop", "tick_host_ms", "max"),
    ("gpu_share", "percent"),
    ("gpu_share", "paused_ms"),
)


class StatusContractTests(unittest.TestCase):
    def test_every_series_renders_from_the_engine_status(self):
        status = json.loads(GOLDEN.read_text())
        self.assertEqual(status["schema_version"], wire.STATUS_SCHEMA_VERSION)
        lines = prometheus_metrics(status).splitlines()
        rendered = {line.split()[0] for line in lines if not line.startswith("#")}
        self.assertEqual(
            [
                name
                for name, path in PROMETHEUS_SERIES.items()
                if path[0] not in SERVER_SECTIONS and name not in rendered
            ],
            [],
        )
        self.assertIn('splash_memory_pressure{state="normal"} 1', lines)
        self.assertIn('splash_thermal_state{state="fair"} 1', lines)
        self.assertIn('splash_thermal_state{state="nominal"} 0', lines)
        self.assertIn("splash_gpu_share_percent 60", lines)
        self.assertIn("splash_gpu_share_paused_milliseconds_total 1234.5", lines)
        self.assertIn('splash_disk_writes_gated{state="budget"} 1', lines)
        self.assertIn('splash_disk_writes_gated{state="no"} 0', lines)
        self.assertIn("splash_disk_read_bytes_total 12345", lines)
        self.assertIn("splash_disk_spilled_kv_read_bytes_total 559600000", lines)
        self.assertIn("splash_disk_weights_read_bytes_total 1973022500", lines)
        self.assertIn("splash_disk_written_bytes_total 67890", lines)
        self.assertIn("splash_disk_written_last_hour_bytes 16384", lines)
        self.assertIn("splash_disk_written_last_day_bytes 65536", lines)
        self.assertIn("splash_cache_token_hit_ratio 0.25", lines)
        self.assertIn(
            'splash_cache_reuse_ends_total{reason="nothing_matched"} 2', lines
        )
        self.assertIn('splash_disk_quota_given_up_total{kind="kv_copies"} 4', lines)
        self.assertIn('splash_disk_quota_given_up_total{kind="states_in_use"} 0', lines)

    def test_every_metric_has_its_type_before_its_samples(self):
        # A scraper reads a metric without a type as untyped: a counter's
        # rate() then holds no reset rule.
        status = json.loads(GOLDEN.read_text())
        types = {}
        untyped = []
        for line in prometheus_metrics(status).splitlines():
            if line.startswith("# TYPE "):
                _, _, name, kind = line.split()
                self.assertNotIn(name, types)
                types[name] = kind
            elif not line.startswith("#"):
                name = re.sub(
                    r"(_bucket|_count|_sum)$", "", line.split("{")[0].split()[0]
                )
                if name not in types:
                    untyped.append(name)
        self.assertEqual(untyped, [])
        self.assertEqual(types["splash_requests_failed_total"], "counter")
        self.assertEqual(types["splash_scheduler_queued"], "gauge")
        self.assertEqual(types["splash_memory_account_bytes"], "gauge")
        self.assertEqual(
            [name for name, kind in types.items() if kind == "counter"],
            [name for name in types if name.endswith("_total")],
        )

    def test_required_leaves_are_exported(self):
        status = json.loads(GOLDEN.read_text())
        paths = set(PROMETHEUS_SERIES.values())
        for path in REQUIRED_EXPORTS:
            with self.subTest(path=path):
                leaf = status
                for key in path:
                    leaf = leaf[key]
                self.assertIsNotNone(leaf)
                self.assertIn(path, paths)

    def test_accounts_render_with_labels(self):
        status = json.loads(GOLDEN.read_text())
        lines = prometheus_metrics(status).splitlines()
        accounts = status["memory_governor"]["accounts"]
        self.assertTrue(accounts)
        for account in accounts:
            label = f'account="{account["name"]}"'
            for measure in ("floor", "current", "cap"):
                self.assertIn(
                    f'splash_memory_account_bytes{{{label},measure="{measure}"}} '
                    f"{account[measure + '_bytes']}",
                    lines,
                )
            self.assertIn(
                f"splash_memory_account_grows_total{{{label}}} {account['grows']}",
                lines,
            )
            self.assertIn(
                f"splash_memory_account_shrinks_total{{{label}}} {account['shrinks']}",
                lines,
            )

    def test_write_behind_counts_are_documented(self):
        # A reader waiting for an idle engine goes by this row of docs/api.md
        # to tell when the restore points queued for their copies (`waiting`)
        # are SSD work still to come.
        status = json.loads(GOLDEN.read_text())
        first, *rest = status["disk"]["write_behind"]
        api = Path(__file__).parents[3] / "docs/api.md"
        documented = [
            re.findall(r"`([^`]+)`", line.split(" | ")[0])
            for line in api.read_text().splitlines()
            if line.startswith("| `disk.write_behind.")
        ]
        self.assertEqual(documented, [[f"disk.write_behind.{first}", *rest]])


class StatusRouteTests(HarnessTestCase):
    def test_resident_experts_keep_their_architecture(self):
        runtime = FakeRuntime()
        architecture = json.loads(GOLDEN.read_text())["architecture"]
        runtime.status_event = native_peer.status_event(architecture=architecture)
        status, _, payload = self.harness(runtime).request("GET", "/status")
        self.assertEqual(status, 200)
        snapshot = json.loads(payload)
        self.assertIsNone(snapshot.get("streamed_experts"))
        self.assertEqual(
            snapshot["architecture"],
            {
                "family": "Qwen4-35B-A3B",
                "gguf_architecture": "qwen4exp",
                "layers": 40,
                "hidden_size": 2048,
                "attention_heads": 16,
                "kv_heads": 2,
                "experts": 256,
                "experts_per_token": 8,
            },
        )

    def test_ready_is_503_while_a_stop_drains(self):
        # A draining server answers every new request with 503
        # server_shutdown, and /ready says it is not ready for one.
        harness = self.harness(FakeRuntime())
        self.assertEqual(harness.request("GET", "/ready")[0], 200)
        self.assertEqual(harness.backend.drain(0), 0)
        status, _, payload = harness.request("GET", "/ready")
        self.assertEqual(
            (status, json.loads(payload)), (503, {"status": "unavailable"})
        )

    def test_probes_and_status_report_a_ready_engine(self):
        harness = self.harness(FakeRuntime())
        status, _, payload = harness.request("GET", "/health")
        self.assertEqual((status, json.loads(payload)), (200, {"status": "ok"}))
        status, _, payload = harness.request("GET", "/ready")
        self.assertEqual((status, json.loads(payload)), (200, {"status": "ready"}))
        status, _, payload = harness.request("GET", "/status")
        snapshot = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertEqual(snapshot["schema_version"], wire.STATUS_SCHEMA_VERSION)
        self.assertIs(snapshot["ready"], True)
        self.assertEqual(snapshot["memory_pressure"], "normal")
        self.assertEqual(snapshot["thermal_state"], "nominal")
        self.assertIs(snapshot["metal"]["healthy"], True)
        self.assertEqual(
            snapshot["transport"],
            {
                "ready": True,
                "recovering": False,
                "stopped": False,
                "pending": 0,
                "pending_limit": 4,
                "restarts": 0,
                "last_crash_trace": None,
                "status_stale": False,
                "status_age_ms": 0.0,
            },
        )
        # The one capability the app reads: the context served now.
        self.assertEqual(snapshot["capabilities"], {"max_context_tokens": 128})

    def test_a_stopped_servers_sections_are_the_golden_the_app_reads(self):
        """What /status says of a server that stopped restarting its engine,
        as the app decodes it (status_transport_golden.json)."""
        runtime = FakeRuntime()
        harness = self.harness(runtime, max_context=131072)
        runtime.ready = False
        refused = wire.StartFailedEvent(
            wire.StartFailureKind.CONFIGURATION,
            wire.ShortfallBound.DEVICE_MEMORY,
            0,
            0,
            0,
            b"--kv-format bf16 is refused",
        )
        with mock.patch.object(backend_api, "print_status"):
            harness.backend._failed(
                "Engine restart failed",
                supervision.EngineFailure(
                    "start_failed", "--kv-format bf16 is refused", 0.0, start=refused
                ),
            )
        snapshot = json.loads(harness.request("GET", "/status")[2])
        self.assertEqual(
            {key: snapshot[key] for key in ("capabilities", "transport")},
            json.loads(TRANSPORT_GOLDEN.read_text()),
        )

    def test_metrics_route_renders_the_engine_status(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        runtime.status_event = native_peer.status_event(
            2,
            thermal_state="serious",
            requests={"submitted": 7, "completed": 5},
            admission={
                "waiting_memory": 2,
                "waiting_concurrency": 1,
                "held_behind_refusal": 4,
                "restoring": 1,
                "suspended": 1,
                "oldest_wait_ms": 1250.0,
            },
            scheduler={
                "queued": 1,
                "waiting_resources": 3,
                "waiting_prefix": 2,
                "prefilling": 2,
                "decoding": 1,
                "waiting_mask": 0,
                "prefill_batches": 10,
                "prefill_rows": 2048,
                "decode_batches": 7,
                "decode_batches_by_width": {
                    "b1": 1,
                    "b2": 2,
                    "b3": 3,
                    "b4": 1,
                },
            },
            kv={
                "pages_allocated": 8,
                "pages_active": 4,
                "extents_active": 1,
                "active_bytes": 4096,
                "pages_cache": 4,
                "pages_free": 2,
                "allocated_bytes": 8192,
                "extent_allocate_max_ms": 2.5,
                "extent_release_max_ms": 0.75,
                "extent_compact_max_ms": 1.5,
            },
            state={
                "entries": 2,
                "pinned": 1,
                "in_use": 1,
                "in_use_evictions": 3,
                "bytes": 4096,
                "active_lanes": 2,
                "publications": 3,
                "evictions": 1,
            },
            cache={
                "hits": 7,
                "cold_misses": 4,
                "reused_tokens": 1024,
                "prompt_tokens": 4096,
                "reused_disk_tokens": 256,
                "token_hit_rate": 0.25,
                "reuse_ends": {
                    "nothing_matched": 4,
                    "prefix_end": 5,
                    "kv_without_state": 1,
                    "disk_read_failed": 1,
                },
                "lazy_junctions": 2,
                "priority_suspensions": 3,
            },
            draft_context={
                "target_prefill_rows": 10000,
                "prompt_end_rows": 2048,
                "materialization_rows": 31,
                "avoided_rows": 7921,
                "restore_skipped": 1,
                "resets": 2,
            },
            constraint_masks={
                "overlap_batches": 5,
                "overlap_requests": 8,
                "last_target_forward_gpu_ms": 72.5,
                "total_target_forward_gpu_ms": 250.0,
                "last_residual_wait_ms": 1.5,
                "total_residual_wait_ms": 12.0,
            },
            memory_actual={
                "current_bytes": 700,
                "peak_bytes": 800,
            },
            memory_governor={"limit_bytes": 1000, "headroom_bytes": 200},
            metrics={
                "ttft_ms": {"p50": 10.0, "p95": 12.5, "samples": 5},
                "prefill_input_tokens": 2048,
                "prefill_wall_ms": 500.0,
                "prefill_tokens_per_second": 4096.0,
                "decode_output_tokens": 32,
                "decode_wall_ms": 64.0,
                "decode_cycle_ms": 80.0,
                "decode_tokens_per_second": 500.0,
                "draft_acceptance_rate": 0.875,
                "capacity_failures": 1,
                "metal_failures": 2,
            },
        )
        status, content_type, payload = harness.request("GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/plain; version=0.0.4; charset=utf-8")
        metrics = payload.decode().splitlines()
        self.assertIn("splash_ready 1", metrics)
        self.assertIn('splash_memory_pressure{state="normal"} 1', metrics)
        self.assertIn('splash_thermal_state{state="serious"} 1', metrics)
        self.assertIn('splash_thermal_state{state="nominal"} 0', metrics)
        self.assertIn("splash_requests_submitted_total 7", metrics)
        self.assertIn("splash_scheduler_waiting_resources 3", metrics)
        self.assertIn("splash_scheduler_waiting_prefix 2", metrics)
        self.assertIn("splash_admission_waiting_memory 2", metrics)
        self.assertIn("splash_admission_waiting_concurrency 1", metrics)
        self.assertIn("splash_admission_held_behind_refusal 4", metrics)
        self.assertIn("splash_admission_restoring 1", metrics)
        self.assertIn("splash_admission_suspended 1", metrics)
        self.assertIn("splash_admission_oldest_wait_milliseconds 1250.0", metrics)
        self.assertIn("splash_scheduler_prefill_rows_total 2048", metrics)
        self.assertIn("splash_scheduler_decode_b3_total 3", metrics)
        self.assertIn("splash_kv_pages_allocated 8", metrics)
        self.assertIn("splash_kv_extents_active 1", metrics)
        self.assertIn("splash_kv_active_bytes 4096", metrics)
        self.assertIn("splash_kv_free_allocated_pages 2", metrics)
        self.assertFalse([line for line in metrics if "splash_kv_pages_free" in line])
        self.assertIn("splash_kv_allocated_bytes 8192", metrics)
        self.assertIn("splash_kv_extent_allocate_max_milliseconds 2.5", metrics)
        self.assertIn("splash_kv_extent_release_max_milliseconds 0.75", metrics)
        self.assertIn("splash_kv_extent_compact_max_milliseconds 1.5", metrics)
        self.assertFalse([line for line in metrics if "_max_ms " in line])
        self.assertIn("splash_state_entries 2", metrics)
        self.assertIn("splash_state_in_use 1", metrics)
        self.assertIn("splash_state_in_use_evictions_total 3", metrics)
        self.assertIn("splash_state_active_lanes 2", metrics)
        self.assertIn("splash_cache_hits_total 7", metrics)
        self.assertIn("splash_cache_cold_misses_total 4", metrics)
        self.assertIn("splash_cache_reused_tokens_total 1024", metrics)
        # The token hit rate is one division, and each start's reuse end is
        # counted by its reason.
        self.assertIn("splash_cache_prompt_tokens_total 4096", metrics)
        self.assertIn("splash_cache_reused_disk_tokens_total 256", metrics)
        self.assertIn("splash_cache_token_hit_ratio 0.25", metrics)
        self.assertIn("# TYPE splash_cache_reuse_ends_total counter", metrics)
        self.assertIn('splash_cache_reuse_ends_total{reason="prefix_end"} 5', metrics)
        self.assertIn(
            'splash_cache_reuse_ends_total{reason="disk_read_failed"} 1', metrics
        )
        self.assertIn("splash_cache_lazy_junctions_total 2", metrics)
        self.assertIn("splash_cache_priority_suspensions_total 3", metrics)
        self.assertIn("splash_target_prefill_rows_total 10000", metrics)
        self.assertIn("splash_draft_context_prompt_end_rows_total 2048", metrics)
        self.assertIn("splash_draft_context_avoided_rows_total 7921", metrics)
        self.assertIn("splash_draft_state_restore_skipped_total 1", metrics)
        self.assertIn("splash_constraint_mask_overlap_batches_total 5", metrics)
        self.assertIn("splash_constraint_mask_overlap_requests_total 8", metrics)
        self.assertIn(
            "splash_constraint_mask_target_forward_gpu_milliseconds 72.5", metrics
        )
        self.assertIn("splash_constraint_mask_residual_wait_milliseconds 1.5", metrics)
        self.assertIn("splash_prefill_input_tokens_total 2048", metrics)
        self.assertIn("splash_prefill_tokens_per_second 4096.0", metrics)
        self.assertIn("splash_decode_output_tokens_total 32", metrics)
        self.assertIn("splash_decode_wall_milliseconds_total 64.0", metrics)
        self.assertIn("splash_decode_cycle_milliseconds_total 80.0", metrics)
        self.assertIn("splash_decode_tokens_per_second 500.0", metrics)
        self.assertIn("splash_capacity_failures_total 1", metrics)
        self.assertIn("splash_metal_failures_total 2", metrics)
        self.assertIn("splash_response_store_entries 0", metrics)
        self.assertIn("splash_memory_headroom_bytes 200", metrics)
        self.assertIn("splash_ttft_p95_milliseconds 12.5", metrics)
        self.assertIn("splash_draft_acceptance_ratio 0.875", metrics)

    def test_health_stays_live_when_native_is_not_ready(self):
        runtime = FakeRuntime()
        runtime.closed = True
        runtime.ready = False
        harness = self.harness(runtime)
        status, _, payload = harness.request("GET", "/health")
        self.assertEqual((status, json.loads(payload)), (200, {"status": "ok"}))
        status, _, payload = harness.request("GET", "/ready")
        self.assertEqual(
            (status, json.loads(payload)), (503, {"status": "unavailable"})
        )
        status, _, payload = harness.request("GET", "/status")
        self.assertFalse(json.loads(payload)["ready"])

    def test_status_identifies_the_http_instance_independently_of_readiness(self):
        first = self.harness(FakeRuntime())
        second = self.harness(FakeRuntime())
        before = first.server.status()["instance"]
        first.backend.runtime.ready = False
        status, _, payload = first.request("GET", "/status")
        snapshot = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertFalse(snapshot["ready"])
        self.assertEqual(snapshot["instance"], before)
        self.assertNotEqual(before["id"], second.server.status()["instance"]["id"])
        self.assertEqual(before["pid"], os.getpid())
        self.assertEqual(before["model"], "test-model")
        self.assertEqual((before["host"], before["port"]), first.server.server_address)
        self.assertGreater(before["started_at"], 0)
        self.assertLessEqual(before["started_at"], time.time())

    def test_critical_memory_pressure_marks_server_unready(self):
        class PressuredRuntime(FakeRuntime):
            def __init__(self):
                super().__init__()
                # The engine is not ready under critical pressure.
                self.status_event = native_peer.status_event(
                    ready=False, memory_pressure="critical"
                )

        harness = self.harness(PressuredRuntime())
        status, _, payload = harness.request("GET", "/ready")
        self.assertEqual(
            (status, json.loads(payload)), (503, {"status": "unavailable"})
        )
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(payload)["ready"])

    def test_vision_capability_is_advertised_by_status_and_models(self):
        for vision, modalities in ((True, ["text", "image", "pdf"]), (False, ["text"])):
            with self.subTest(vision=vision):
                harness = self.harness(
                    FakeRuntime(), vision=vision, served_model_names=("local",)
                )
                status, _, payload = harness.request("GET", "/status")
                self.assertEqual(status, 200)
                snapshot = json.loads(payload)
                self.assertIs(snapshot["vision"], vision)
                self.assertEqual(snapshot["input_modalities"], modalities)
                status, _, payload = harness.request("GET", "/v1/models")
                self.assertEqual(status, 200)
                models = json.loads(payload)["data"]
                self.assertEqual(
                    [model["id"] for model in models], ["test-model", "local"]
                )
                for model in models:
                    self.assertIs(model["vision"], vision)
                    self.assertEqual(model["input_modalities"], modalities)
                    # What a client checks an attachment against.
                    self.assertEqual(
                        model["limits"],
                        {
                            "request_bytes": serve_options.DEFAULT_MAX_REQUEST_BYTES,
                            "images": 1024,
                            "image_bytes": 32 * 1024 * 1024,
                            "image_source_pixels": 33_554_432,
                            "image_jpeg_source_pixels": 67_108_864,
                            "image_aspect": 200,
                            "pdf_bytes": 64 * 1024 * 1024,
                            "pdf_pages": 64,
                        },
                    )
                    status, _, detail = harness.request(
                        "GET", f"/v1/models/{model['id']}"
                    )
                    self.assertEqual((status, json.loads(detail)), (200, model))

    def test_status_reports_whether_requests_switch_the_reasoning(self):
        # A Qwen request's effort opens the think block or leaves it out;
        # Flint's model decides each turn.
        for chat_format, switch in ((QWEN, True), (FLINT, False)):
            with self.subTest(switch=switch):
                harness = self.harness(FakeRuntime(), chat_format=chat_format)
                status, _, payload = harness.request("GET", "/status")
                self.assertEqual(status, 200)
                self.assertIs(json.loads(payload)["reasoning_switch"], switch)


if __name__ == "__main__":
    unittest.main()
