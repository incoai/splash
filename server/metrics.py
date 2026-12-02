"""Usage, metrics and Prometheus text rendering for request results."""

from __future__ import annotations

import math
import threading
from collections import deque

from .latency import prometheus_latency


def is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def label_value(text):
    """A label value in the Prometheus text format: backslash, double quote
    and line feed escaped."""
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


# Each gauge or counter Prometheus reads from the status, by the path of
# keys to its value.
PROMETHEUS_SERIES = {
    "splash_ready": ("ready",),
    "splash_metal_healthy": ("metal", "healthy"),
    "splash_transport_pending": ("transport", "pending"),
    "splash_frontend_active": ("frontend", "active"),
    "splash_frontend_waiting": ("frontend", "waiting"),
    "splash_requests_submitted_total": ("requests", "submitted"),
    "splash_requests_completed_total": ("requests", "completed"),
    "splash_requests_cancelled_total": ("requests", "cancelled"),
    "splash_requests_timed_out_total": ("requests", "timed_out"),
    "splash_requests_failed_total": ("requests", "failed"),
    "splash_scheduler_queued": ("scheduler", "queued"),
    "splash_scheduler_waiting_resources": ("scheduler", "waiting_resources"),
    "splash_scheduler_waiting_prefix": ("scheduler", "waiting_prefix"),
    "splash_cache_resource_suspensions_total": ("cache", "resource_suspensions"),
    "splash_cache_priority_suspensions_total": ("cache", "priority_suspensions"),
    "splash_cache_resource_resumptions_total": ("cache", "resource_resumptions"),
    "splash_cache_resource_replay_tokens_total": (
        "cache",
        "resource_replay_tokens",
    ),
    "splash_scheduler_prefilling": ("scheduler", "prefilling"),
    "splash_scheduler_decoding": ("scheduler", "decoding"),
    "splash_scheduler_waiting_mask": ("scheduler", "waiting_mask"),
    "splash_scheduler_prefill_batches_total": ("scheduler", "prefill_batches"),
    "splash_scheduler_prefill_rows_total": ("scheduler", "prefill_rows"),
    "splash_scheduler_decode_batches_total": ("scheduler", "decode_batches"),
    "splash_scheduler_decode_gap_target_milliseconds": (
        "scheduler",
        "decode_gap_target_ms",
    ),
    "splash_scheduler_contended_prefill_p99_milliseconds": (
        "scheduler",
        "contended_prefill_ms",
        "p99",
    ),
    "splash_scheduler_contended_prefill_max_milliseconds": (
        "scheduler",
        "contended_prefill_ms",
        "max",
    ),
    "splash_scheduler_bound_cuts_total": ("scheduler", "bound_cuts"),
    "splash_scheduler_index_page_conflicts_total": (
        "scheduler",
        "index_page_conflicts",
    ),
    "splash_scheduler_replans_total": ("scheduler", "replans"),
    "splash_kv_pages_allocated": ("kv", "pages_allocated"),
    "splash_kv_pages_active": ("kv", "pages_active"),
    "splash_kv_extents_active": ("kv", "extents_active"),
    "splash_kv_active_bytes": ("kv", "active_bytes"),
    "splash_kv_pages_cache": ("kv", "pages_cache"),
    "splash_kv_free_allocated_pages": ("kv", "pages_free"),
    "splash_kv_allocated_bytes": ("kv", "allocated_bytes"),
    "splash_kv_reclaimable_bytes": ("kv", "reclaimable_bytes"),
    "splash_kv_extent_allocations_total": ("kv", "extent_allocations"),
    "splash_kv_extent_releases_total": ("kv", "extent_releases"),
    "splash_kv_extent_allocate_max_milliseconds": (
        "kv",
        "extent_allocate_max_ms",
    ),
    "splash_kv_extent_release_max_milliseconds": (
        "kv",
        "extent_release_max_ms",
    ),
    "splash_kv_extent_compactions_total": ("kv", "extent_compactions"),
    "splash_kv_pages_moved_total": ("kv", "pages_moved"),
    "splash_kv_extent_compact_max_milliseconds": (
        "kv",
        "extent_compact_max_ms",
    ),
    "splash_state_entries": ("state", "entries"),
    "splash_state_pinned": ("state", "pinned"),
    "splash_state_in_use": ("state", "in_use"),
    "splash_state_in_use_evictions_total": ("state", "in_use_evictions"),
    "splash_state_bytes": ("state", "bytes"),
    "splash_state_active_lanes": ("state", "active_lanes"),
    "splash_state_publications_total": ("state", "publications"),
    "splash_state_evictions_total": ("state", "evictions"),
    "splash_disk_capacity_bytes": ("disk", "capacity_bytes"),
    "splash_disk_limit_bytes": ("disk", "limit_bytes"),
    "splash_disk_used_bytes": ("disk", "used_bytes"),
    "splash_disk_volume_available_bytes": ("disk", "volume_available_bytes"),
    "splash_disk_write_budget_bytes": ("disk", "write_budget_bytes"),
    "splash_disk_read_bytes_total": ("disk", "read_bytes"),
    "splash_disk_spilled_kv_read_bytes_total": ("disk", "spilled_kv_read_bytes"),
    "splash_disk_weights_read_bytes_total": ("disk", "weights_read_bytes"),
    "splash_disk_written_bytes_total": ("disk", "written_bytes"),
    "splash_disk_written_last_hour_bytes": ("disk", "written_last_hour_bytes"),
    "splash_disk_written_last_day_bytes": ("disk", "written_last_day_bytes"),
    "splash_cache_hits_total": ("cache", "hits"),
    "splash_cache_cold_misses_total": ("cache", "cold_misses"),
    "splash_cache_reused_tokens_total": ("cache", "reused_tokens"),
    # The started requests' prompt tokens, and of the reused tokens those the
    # SSD cache restored: reused over prompt tokens is the token hit rate.
    "splash_cache_prompt_tokens_total": ("cache", "prompt_tokens"),
    "splash_cache_reused_disk_tokens_total": ("cache", "reused_disk_tokens"),
    "splash_cache_token_hit_ratio": ("cache", "token_hit_rate"),
    "splash_cache_deduplicated_kv_tokens_total": ("cache", "deduplicated_kv_tokens"),
    "splash_cache_lazy_junctions_total": ("cache", "lazy_junctions"),
    "splash_target_prefill_rows_total": (
        "draft_context",
        "target_prefill_rows",
    ),
    "splash_draft_context_prompt_end_rows_total": (
        "draft_context",
        "prompt_end_rows",
    ),
    "splash_draft_context_materialization_rows_total": (
        "draft_context",
        "materialization_rows",
    ),
    "splash_draft_context_avoided_rows_total": (
        "draft_context",
        "avoided_rows",
    ),
    "splash_draft_state_restore_skipped_total": (
        "draft_context",
        "restore_skipped",
    ),
    "splash_draft_state_resets_total": ("draft_context", "resets"),
    "splash_constraint_mask_overlap_batches_total": (
        "constraint_masks",
        "overlap_batches",
    ),
    "splash_constraint_mask_overlap_requests_total": (
        "constraint_masks",
        "overlap_requests",
    ),
    "splash_constraint_mask_target_forward_gpu_milliseconds": (
        "constraint_masks",
        "last_target_forward_gpu_ms",
    ),
    "splash_constraint_mask_residual_wait_milliseconds": (
        "constraint_masks",
        "last_residual_wait_ms",
    ),
    "splash_image_encodes_total": ("images", "encodes"),
    "splash_image_embedding_reuses_total": ("images", "embedding_reuses"),
    "splash_image_embedding_evictions_total": ("images", "embedding_evictions"),
    "splash_image_arena_bytes": ("images", "arena_bytes"),
    "splash_image_cached_bytes": ("images", "cached_bytes"),
    "splash_memory_current_bytes": ("memory_actual", "current_bytes"),
    "splash_memory_peak_bytes": ("memory_actual", "peak_bytes"),
    "splash_memory_denied_reservations_total": (
        "memory_governor",
        "denied_reservations",
    ),
    "splash_memory_limit_bytes": ("memory_governor", "limit_bytes"),
    "splash_memory_headroom_bytes": ("memory_governor", "headroom_bytes"),
    "splash_memory_owed_bytes": ("memory_governor", "owed", "bytes"),
    "splash_memory_owed_transfers": ("memory_governor", "owed", "transfers"),
    "splash_memory_claims_waiting": ("memory_governor", "claims", "waiting"),
    "splash_memory_claims_bytes": ("memory_governor", "claims", "bytes"),
    "splash_streamed_experts_chunks": ("streamed_experts", "chunks"),
    "splash_streamed_experts_shrinks_total": ("streamed_experts", "shrinks"),
    "splash_streamed_experts_regrows_total": ("streamed_experts", "regrows"),
    "splash_kv_spill_converted_total": ("kv_spill", "requests", "converted"),
    "splash_loop_max_tick_milliseconds": ("loop", "max_tick_ms"),
    "splash_loop_tick_host_p99_milliseconds": ("loop", "tick_host_ms", "p99"),
    "splash_loop_tick_host_max_milliseconds": ("loop", "tick_host_ms", "max"),
    "splash_admission_waiting_memory": ("admission", "waiting_memory"),
    "splash_admission_waiting_concurrency": ("admission", "waiting_concurrency"),
    "splash_admission_held_behind_refusal": ("admission", "held_behind_refusal"),
    "splash_admission_restoring": ("admission", "restoring"),
    "splash_admission_suspended": ("admission", "suspended"),
    "splash_admission_oldest_wait_milliseconds": ("admission", "oldest_wait_ms"),
    "splash_ttft_p50_milliseconds": ("metrics", "ttft_ms", "p50"),
    "splash_ttft_p95_milliseconds": ("metrics", "ttft_ms", "p95"),
    "splash_itl_p50_milliseconds": ("metrics", "itl_ms", "p50"),
    "splash_itl_p95_milliseconds": ("metrics", "itl_ms", "p95"),
    "splash_decode_gap_p50_milliseconds": ("metrics", "decode_gap_ms", "p50"),
    "splash_decode_gap_p99_milliseconds": ("metrics", "decode_gap_ms", "p99"),
    "splash_decode_gap_max_milliseconds": ("metrics", "decode_gap_ms", "max"),
    "splash_decode_gaps_total": ("metrics", "decode_gap_ms", "samples"),
    "splash_prefill_input_tokens_total": ("metrics", "prefill_input_tokens"),
    "splash_prefill_wall_milliseconds_total": ("metrics", "prefill_wall_ms"),
    "splash_prefill_tokens_per_second": (
        "metrics",
        "prefill_tokens_per_second",
    ),
    "splash_decode_output_tokens_total": ("metrics", "decode_output_tokens"),
    "splash_decode_wall_milliseconds_total": ("metrics", "decode_wall_ms"),
    "splash_decode_cycle_milliseconds_total": ("metrics", "decode_cycle_ms"),
    "splash_decode_tokens_per_second": (
        "metrics",
        "decode_tokens_per_second",
    ),
    "splash_drafted_tokens_total": ("metrics", "drafted_tokens"),
    "splash_accepted_draft_tokens_total": ("metrics", "accepted_draft_tokens"),
    "splash_draft_acceptance_ratio": ("metrics", "draft_acceptance_rate"),
    "splash_capacity_failures_total": ("metrics", "capacity_failures"),
    "splash_metal_failures_total": ("metrics", "metal_failures"),
    "splash_response_store_entries": ("response_store", "entries"),
    "splash_response_store_bytes": ("response_store", "bytes"),
}


def prometheus_metrics(status):
    """Render low-cardinality metrics directly from the native status."""

    def value(path):
        current = status
        for key in path:
            if not isinstance(current, dict) or key not in current:
                return None
            current = current[key]
        if isinstance(current, bool):
            return 1 if current else 0
        if is_finite_number(current):
            return current
        return None

    lines = ["# HELP splash_info Splash runtime metrics."]

    def family(name, samples):
        """`samples` of the metric `name`, under its type: a counter where
        the name ends in `_total`, as Prometheus names counters, else a
        gauge."""
        if samples:
            kind = "counter" if name.endswith("_total") else "gauge"
            lines.append(f"# TYPE {name} {kind}")
            lines.extend(samples)

    family("splash_info", ['splash_info{runtime="native"} 1'])
    pressure = status.get("memory_pressure")
    family(
        "splash_memory_pressure",
        [
            f'splash_memory_pressure{{state="{state}"}} {1 if pressure == state else 0}'
            for state in ("normal", "warning", "critical")
        ],
    )
    thermal = status.get("thermal_state")
    family(
        "splash_thermal_state",
        [
            f'splash_thermal_state{{state="{state}"}} {1 if thermal == state else 0}'
            for state in ("nominal", "fair", "serious", "critical")
        ],
    )
    gated = status.get("disk", {}).get("writes_gated")
    family(
        "splash_disk_writes_gated",
        [
            f'splash_disk_writes_gated{{state="{state}"}} {1 if gated == state else 0}'
            for state in ("no", "budget", "closed")
        ],
    )
    accounts = status.get("memory_governor", {}).get("accounts", ())
    labels = [f'account="{label_value(account["name"])}"' for account in accounts]
    family(
        "splash_memory_account_bytes",
        [
            f'splash_memory_account_bytes{{{label},measure="{measure}"}} '
            f"{account[measure + '_bytes']}"
            for label, account in zip(labels, accounts)
            for measure in ("floor", "current", "cap")
        ],
    )
    for measure in ("grows", "shrinks"):
        name = f"splash_memory_account_{measure}_total"
        family(
            name,
            [
                f"{name}{{{label}}} {account[measure]}"
                for label, account in zip(labels, accounts)
            ],
        )
    # Starts by why their reuse stopped, and copies the SSD quota gave up by
    # kind: one labelled counter each.
    for name, path, label in (
        ("splash_cache_reuse_ends_total", ("cache", "reuse_ends"), "reason"),
        ("splash_disk_quota_given_up_total", ("disk", "quota_given_up"), "kind"),
    ):
        counts = status
        for key in path:
            counts = counts.get(key, {}) if isinstance(counts, dict) else {}
        family(
            name,
            [
                f'{name}{{{label}="{label_value(key)}"}} {count}'
                for key, count in counts.items()
                if is_finite_number(count)
            ],
        )
    # The calls the model wrote that were not returned as calls, by reason
    # (output.REJECTED_CALL_REASONS).
    rejected = status.get("tool_calls", {}).get("rejected", {})
    family(
        "splash_tool_calls_rejected_total",
        [
            f'splash_tool_calls_rejected_total{{reason="{label_value(reason)}"}} {count}'
            for reason, count in rejected.items()
            if is_finite_number(count)
        ],
    )
    # The schema keywords best-effort answers were generated without.
    unenforced = status.get("structured_output", {}).get("keywords_not_enforced", {})
    family(
        "splash_schema_keywords_not_enforced_total",
        [
            "splash_schema_keywords_not_enforced_total"
            f'{{keyword="{label_value(keyword)}"}} {count}'
            for keyword, count in unenforced.items()
            if is_finite_number(count)
        ],
    )
    # One counter per decode width the engine reports, b1 to its maximum
    # batch width.
    widths = status.get("scheduler", {}).get("decode_batches_by_width", {})
    for width, count in widths.items():
        if is_finite_number(count):
            name = f"splash_scheduler_decode_{width}_total"
            family(name, [f"{name} {count}"])
    for name, path in PROMETHEUS_SERIES.items():
        metric_value = value(path)
        if metric_value is not None:
            family(name, [f"{name} {metric_value}"])
    lines.extend(prometheus_latency(status.get("latency", {})))
    return "\n".join(lines) + "\n"


def usage_dict(result, job):
    return {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.prompt_tokens + result.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": result.cache.matched_tokens,
            **result.cache.reuse(),
        },
        "completion_tokens_details": {"reasoning_tokens": job.reasoning_tokens},
    }


def timings_dict(result):
    """llama-server-compatible counts and request lifecycle timings.

    Counts are final totals. Rates exclude cached prompt tokens and the first
    emission respectively: those tokens precede the intervals being measured.
    These are elapsed request intervals, not isolated GPU execution times.
    """
    latency = result.metrics["request_latency"]
    prompt_ms = latency.get("start_to_first_token_ms", 0.0)
    prompt_rate = result.prefill_tokens * 1000.0 / prompt_ms if prompt_ms else 0.0
    timings = {
        "prompt_n": result.prompt_tokens,
        "prompt_ms": prompt_ms,
        "prompt_per_second": prompt_rate if math.isfinite(prompt_rate) else 0.0,
        "predicted_n": result.completion_tokens,
        "predicted_ms": latency.get("first_token_to_done_ms", 0.0),
        "predicted_per_second": latency.get("stream_tokens_per_second", 0.0),
        "cache_n": result.cache.matched_tokens,
    }
    if result.drafted_tokens:
        timings.update(
            draft_n=result.drafted_tokens,
            draft_n_accepted=result.accepted_draft_tokens,
        )
    return timings


def metrics_dict(result):
    # The first native emission can contain a whole speculative block. Its
    # generation precedes TTFT, so none of those tokens belong in the interval
    # from first emission to Done. Native command throughput lives in /status.
    decode_tokens = max(0, result.completion_tokens - result.first_token_batch_tokens)
    latency = {}
    intervals = (
        ("start_to_first_token_ms", result.start_to_first_token_ms),
        ("first_token_to_done_ms", result.first_token_to_done_ms),
        ("wall_ms", result.request_wall_ms),
    )
    for name, milliseconds in intervals:
        if math.isfinite(milliseconds) and milliseconds >= 0:
            latency[name] = milliseconds
    if (
        result.completion_tokens > 0
        and "wall_ms" in latency
        and "first_token_to_done_ms" in latency
        and latency["wall_ms"] >= latency["first_token_to_done_ms"]
    ):
        latency["ttft_ms"] = latency["wall_ms"] - latency["first_token_to_done_ms"]
        if (
            "start_to_first_token_ms" in latency
            and latency["ttft_ms"] >= latency["start_to_first_token_ms"]
        ):
            latency["queue_to_start_ms"] = (
                latency["ttft_ms"] - latency["start_to_first_token_ms"]
            )
    if (
        result.first_token_batch_tokens > 0
        and decode_tokens > 0
        and latency.get("first_token_to_done_ms", 0) > 0
    ):
        rate = decode_tokens * 1000.0 / latency["first_token_to_done_ms"]
        if math.isfinite(rate):
            latency["stream_tokens_per_second"] = rate
    cache_info = result.cache
    cache = {
        "status": cache_info.status,
        "matched_tokens": cache_info.matched_tokens,
        "deduplicated_tokens": cache_info.deduplicated_tokens,
        "lane": cache_info.lane if cache_info.lane >= 0 else None,
    }
    metrics = {
        "prefill": {"tokens": result.prefill_tokens},
        "decode": {"tokens": decode_tokens},
        # Native DoneEvent intervals are request lifecycle timing, not summed
        # executor command/GPU time. Native batch throughput lives in /status.
        "request_latency": latency,
        "cache": cache,
        "engine": engine_dict(result.engine_timing),
    }
    if result.drafted_tokens:
        metrics["speculation"] = {
            "drafted_tokens": result.drafted_tokens,
            "accepted_draft_tokens": result.accepted_draft_tokens,
            "cycles": result.draft_cycles,
        }
    return metrics


# Microseconds per millisecond, for the engine record's wall fields.
MICROS_PER_MILLISECOND = 1000.0


def engine_dict(timing):
    """Render an engine timing record with its walls in milliseconds.

    A request's prefill and decode walls are the full wall of every command it
    rode in, so concurrent requests' walls overlap rather than sum.
    """
    return {
        "prefill_start_tokens": timing.prefill_start_tokens,
        "prefilled_tokens": timing.prefilled_tokens,
        "prefill_wall_ms": timing.prefill_wall_micros / MICROS_PER_MILLISECOND,
        "decode_wall_ms": timing.decode_wall_micros / MICROS_PER_MILLISECOND,
        "decode_steps": timing.decode_steps,
        "suspensions": timing.suspensions,
        "decode_suspensions": timing.decode_suspensions,
        "replay_tokens": timing.replay_tokens,
    }


# The newest finished-request records `GET /requests` serves.
REQUEST_RECORDS_CAPACITY = 1024


class RequestRecords:
    """A bounded, thread-safe ring of finished-request records.

    Appending is O(1) and evicts the oldest record once the ring holds
    `capacity`. Records must not be mutated after they are appended: readers
    receive the same dicts, outside the lock.
    """

    def __init__(self, capacity=REQUEST_RECORDS_CAPACITY):
        """Create an empty ring holding at most `capacity` records."""
        if capacity <= 0:
            raise ValueError("request record capacity must be positive")
        self._records = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def append(self, record):
        """Add one finished request's record, evicting the oldest when full."""
        with self._lock:
            self._records.append(record)

    def finished_after(self, since_unix_ms=None):
        """Return the held records oldest first, optionally only those whose
        `finished_unix_ms` is later than `since_unix_ms`."""
        with self._lock:
            records = list(self._records)
        if since_unix_ms is None:
            return records
        return [
            record for record in records if record["finished_unix_ms"] > since_unix_ms
        ]
