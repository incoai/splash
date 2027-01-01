"""Readers of the engine's status for the live page: a missing number reads as 0, a
missing section as empty."""

import dataclasses
import enum
import math

from .status_fields import number_or_zero, object_at


class Role(enum.Enum):
    """What a phase means for the page; a segment of the timeline is drawn by it."""

    # Not yet admitted, so no lane (runtime/engine/Scheduler.cpp).
    AWAITING = "awaiting"
    PREFILL = "prefill"
    DECODE = "decode"
    # Holds its lane without computing, such as decode waiting for a grammar mask.
    WAITING = "waiting"


# Each phase's role, and whether a request in it is generating.
_PHASES = {
    "queued": (Role.AWAITING, False),
    "waiting_resources": (Role.AWAITING, False),
    "waiting_prefix": (Role.AWAITING, False),
    "prefill": (Role.PREFILL, False),
    "decode": (Role.DECODE, True),
    "waiting_mask": (Role.WAITING, True),
}
_OTHER_PHASE = (Role.WAITING, False)


@dataclasses.dataclass(frozen=True)
class Tokens:
    """A request's prompt tokens processed and tokens generated, at one moment."""

    prompt: float = 0
    generated: float = 0


@dataclasses.dataclass(frozen=True)
class Request:
    """One of the engine's active requests."""

    id: object
    phase: str | None
    priority: str | None
    prompt_tokens: float
    prompt_processed: float
    generated_tokens: float
    max_new_tokens: float
    kv_mode: str | None
    age_ms: float

    @classmethod
    def from_entry(cls, entry):
        return cls(
            id=entry["id"],
            phase=entry.get("phase"),
            priority=entry.get("priority"),
            prompt_tokens=number_or_zero(entry.get("prompt_tokens")),
            prompt_processed=number_or_zero(entry.get("prompt_processed")),
            generated_tokens=number_or_zero(entry.get("generated_tokens")),
            max_new_tokens=number_or_zero(entry.get("max_new_tokens")),
            kv_mode=entry.get("kv_mode"),
            age_ms=number_or_zero(entry.get("age_ms")),
        )

    def totals(self):
        return {
            "id": self.id,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "max_new_tokens": self.max_new_tokens,
        }

    @property
    def tokens(self):
        return Tokens(self.prompt_processed, self.generated_tokens)

    @property
    def role(self):
        return _PHASES.get(self.phase, _OTHER_PHASE)[0]

    @property
    def decoding(self):
        return _PHASES.get(self.phase, _OTHER_PHASE)[1]

    def pages_held(self, block_tokens):
        """An estimate: the engine does not report a request's pages."""
        return math.ceil((self.prompt_processed + self.generated_tokens) / block_tokens)

    def pages_needed(self, block_tokens):
        tokens = max(self.prompt_tokens, self.prompt_processed) + self.generated_tokens
        return math.ceil(tokens / block_tokens)


def active_requests(status):
    return [
        Request.from_entry(entry)
        for entry in status.get("active_requests") or ()
        if isinstance(entry, dict) and "id" in entry
    ]


def budget(status):
    return object_at(status, "memory_plan", "budget")


def lane_count(status):
    """The most requests one decode pass carries."""
    return int(number_or_zero(budget(status).get("maximum_batch_width")))


def block_tokens(status):
    return int(number_or_zero(object_at(status, "kv").get("block_tokens")))


def model_name(status):
    return object_at(status, "instance").get("model") or object_at(
        status, "memory_plan", "model"
    ).get("model_name")


def numbers_or_zero(source, *names, **renamed):
    """source's fields under names, and the fields renamed names, each as a number
    or 0."""
    fields = {name: name for name in names} | renamed
    return {name: number_or_zero(source.get(field)) for name, field in fields.items()}


def scheduler(status):
    return numbers_or_zero(
        object_at(status, "scheduler"),
        "queued",
        "waiting_resources",
        "waiting_prefix",
        "prefilling",
        "decoding",
        "waiting_mask",
        "decode_gap_target_ms",
    )


def admission(status):
    return numbers_or_zero(
        object_at(status, "admission"),
        "waiting",
        "waiting_memory",
        "waiting_concurrency",
        "restoring",
        "suspended",
        "held_behind_refusal",
        "oldest_wait_ms",
    ) | {"draining": object_at(status, "admission").get("draining") is True}


def governor(status):
    """The room the engine's memory governor gives, against its own budget and against
    what macOS can spare: the two rules that refuse a reservation."""
    source = object_at(status, "memory_governor")
    return {
        **numbers_or_zero(
            source,
            "denied_reservations",
            "limit_bytes",
            "charged_bytes",
            "headroom_bytes",
            "host_spare_bytes",
            "host_spare_reserve_bytes",
            "host_headroom_bytes",
        ),
        "host_measured": source.get("host_measurement_valid") is True,
        "system_pressure": source.get("system_pressure"),
        **numbers_or_zero(
            object_at(source, "claims"),
            claims_waiting="waiting",
            claims_bytes="bytes",
            claims_oldest_ms="oldest_ms",
        ),
    }


def reuse_ends(status):
    return {
        name: number_or_zero(count)
        for name, count in object_at(status, "cache", "reuse_ends").items()
    }


def _distribution(source):
    return numbers_or_zero(source, "p50", "p95", "max", "total", "samples")


def performance(status):
    metrics = object_at(status, "metrics")
    return {
        **numbers_or_zero(
            object_at(metrics, "ttft_ms"), ttft_p50_ms="p50", ttft_p95_ms="p95"
        ),
        **numbers_or_zero(
            object_at(metrics, "itl_ms"), itl_p50_ms="p50", itl_p95_ms="p95"
        ),
        "ttft_parts": {
            name: _distribution(part)
            for name, part in object_at(metrics, "ttft_parts_ms").items()
            if isinstance(part, dict)
        },
        "decode_gaps": {
            name: numbers_or_zero(cause, "gaps", "ms")
            for name, cause in object_at(metrics, "decode_gap_causes").items()
            if isinstance(cause, dict)
        },
        "decode_gap_ms": _distribution(object_at(metrics, "decode_gap_ms")),
        **numbers_or_zero(
            metrics,
            "decode_tokens_per_second",
            "prefill_tokens_per_second",
            "draft_acceptance_rate",
        ),
    }


def ane(status):
    split = object_at(status, "ane_ffn")
    return {
        "state": split.get("state"),
        "reason": split.get("reason"),
        **numbers_or_zero(
            split,
            "share",
            "minimum_rows",
            "split_commands",
            "evaluations",
            "reruns",
            "ane_ms",
        ),
    }


def passes_by_width(status):
    """Decode passes since the engine started, by how many requests they carried."""
    return {
        int(name.removeprefix("b")): number_or_zero(count)
        for name, count in object_at(
            status, "scheduler", "decode_batches_by_width"
        ).items()
        # The engine names each width b1, b2 and on.
        if name.removeprefix("b").isdigit()
    }


def counters(status):
    timing = object_at(status, "model_timing")
    metrics = object_at(status, "metrics")
    return {
        **numbers_or_zero(object_at(timing, "prefill"), gpu_prefill="total_gpu_ms"),
        **numbers_or_zero(object_at(timing, "decode"), gpu_decode="total_gpu_ms"),
        **numbers_or_zero(object_at(status, "ane_ffn"), ane="ane_ms"),
        **numbers_or_zero(
            metrics,
            computed="prefill_input_tokens",
            generated="decode_output_tokens",
            drafted="drafted_tokens",
            accepted="accepted_draft_tokens",
        ),
        **numbers_or_zero(object_at(status, "cache"), reused="reused_tokens"),
        # A pass of two requests counts twice.
        "lane_passes": sum(
            width * count for width, count in passes_by_width(status).items()
        ),
        **numbers_or_zero(
            object_at(status, "scheduler"), "prefill_units", "decode_batches"
        ),
    }


def health(status):
    """What went wrong or holds the engine back."""
    metal = object_at(status, "metal")
    weights = object_at(status, "weights")
    gpu_share = object_at(status, "gpu_share")
    return {
        **numbers_or_zero(
            object_at(status, "requests"),
            "submitted",
            "completed",
            "cancelled",
            "timed_out",
            "failed",
        ),
        "metal_healthy": metal.get("healthy") is not False,
        "metal_failure": metal.get("failure_reason") or "",
        **numbers_or_zero(
            object_at(status, "metrics"), "metal_failures", "capacity_failures"
        ),
        # None when the engine does not say, which the page leaves out.
        "gpu_share_percent": gpu_share.get("percent"),
        **numbers_or_zero(gpu_share, gpu_paused_ms="paused_ms"),
        **numbers_or_zero(object_at(status, "memory_governor"), "denied_reservations"),
        "ssd_writes_gated": object_at(status, "disk").get("writes_gated"),
        "weights_restoring": weights.get("restoring") is True,
        **numbers_or_zero(weights, weights_restore_failures="restore_failures"),
    }


def memory(status):
    plan = budget(status)
    return {
        # target_weights_bytes includes a LoRA adapter's matrices: the engine plans
        # them as part of the target, and reports no figure of their own.
        **numbers_or_zero(
            plan,
            "target_weights_bytes",
            "draft_weights_bytes",
            "vision_weights_bytes",
            physical_bytes="physical_memory_bytes",
            budget_bytes="hard_budget_bytes",
            ane_bytes="ane_ffn_bytes",
        ),
        "scratch_bytes": sum(
            numbers_or_zero(
                plan,
                "shared_prefill_bytes",
                "shared_decode_bytes",
                "pipeline_reserve_bytes",
                "runtime_overhead_reserve_bytes",
            ).values()
        ),
        **numbers_or_zero(object_at(status, "state"), state_bytes="allocated_bytes"),
        **numbers_or_zero(
            object_at(status, "memory_actual"), allocated_bytes="current_bytes"
        ),
        "weights_released": object_at(status, "weights").get("released") is True,
    }


def kv(status):
    return {
        "block_tokens": block_tokens(status),
        **numbers_or_zero(
            budget(status),
            page_bytes="kv_page_bytes",
            extent_pages="kv_extent_pages",
            capacity_pages="kv_capacity_pages",
        ),
        **numbers_or_zero(
            object_at(status, "kv"),
            "pages_allocated",
            "pages_active",
            "pages_cache",
            "pages_free",
            "allocated_bytes",
            "extent_compactions",
            "pages_moved",
        ),
    }


def ssd(status):
    disk = object_at(status, "disk")
    cache = object_at(status, "cache")
    spill = object_at(status, "kv_spill", "pages")
    return {
        "persistent": disk.get("persistent") is True,
        "off_reason": disk.get("off_reason"),
        **numbers_or_zero(
            disk,
            "limit_bytes",
            "used_bytes",
            "kv_bytes",
            "kv_blocks",
            "kv_copies",
            "kv_demotions",
            "kv_restores",
            "volume_available_bytes",
        ),
        **numbers_or_zero(spill, "spilled_bytes", spilled_pages="spilled"),
        **numbers_or_zero(
            cache,
            "hits",
            "hit_rate",
            "token_hit_rate",
            "reused_disk_tokens",
            "resource_suspensions",
            "resource_resumptions",
        ),
    }
