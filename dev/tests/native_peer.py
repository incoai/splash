"""The engine's side of the native wire, for fake engines and golden tests;
production is server/protocol.py."""

import array
import json
import os
import struct
from dataclasses import replace

from server import protocol as wire

_HEADER = struct.Struct("<4sHHQ")
_REQUEST = struct.Struct("<QBBQQIIIffIffffQIIIQQIIIIII16sIQ")
_IMAGE_SPAN = struct.Struct("<IIIIIIQQ")
_MASK_RESPONSE = struct.Struct("<QQII")
_ID = struct.Struct("<Q")
# Correlation id, percent.
_GPU_SHARE = struct.Struct("<QI")
# Request id, span index; the pixels follow.
_IMAGE_PIXELS = struct.Struct("<QI")


def request_frame(**overrides) -> wire.RequestFrame:
    """A valid text request with neutral values, each override replacing one
    field."""
    request = wire.RequestFrame(
        request_id=1,
        priority=wire.RequestPriority.NORMAL,
        absolute_deadline_unix_micros=1,
        remaining_deadline_micros=1,
        logical_max_output_tokens=1,
        prompt_tokens=array.array("I", (1,)),
        sampling=wire.SamplingParameters(),
        seed=0,
        constraint=wire.ConstraintMode.NONE,
        image_spans=(),
        score_tokens=(),
        generation_prompt_tokens=0,
        flags=wire.RequestFlag(0),
        cache_salt=0,
    )
    return replace(request, **overrides)


def status_event(correlation_id: int = 1, **fields) -> wire.StatusJsonEvent:
    """A schema-current status document of a ready, healthy engine; each field
    replaces a top-level key, and None removes it."""
    document = {
        "schema_version": wire.STATUS_SCHEMA_VERSION,
        "ready": True,
        "memory_pressure": "normal",
        "thermal_state": "nominal",
        "metal": {"healthy": True},
    }
    for key, value in fields.items():
        if value is None:
            document.pop(key, None)
        else:
            document[key] = value
    return wire.StatusJsonEvent(
        correlation_id, json.dumps(document, separators=(",", ":")).encode()
    )


def _event_payload(event: wire.EngineEvent) -> tuple[wire.FrameType, bytes]:
    match event:
        case wire.WarmingEvent():
            return wire.FrameType.WARMING, struct.pack(
                "<II", event.steps_done, event.steps
            )
        case wire.ReadyEvent():
            return wire.FrameType.READY, struct.pack(
                f"<IIBIII{len(event.stop_token_ids)}I{len(os.fsencode(event.replies_file or ''))}s",
                event.max_concurrent_requests,
                event.max_context_tokens,
                event.vision,
                event.vocabulary_size,
                event.mask_rows,
                len(event.stop_token_ids),
                *event.stop_token_ids,
                os.fsencode(event.replies_file or ""),
            )
        case wire.StartFailedEvent():
            return wire.FrameType.START_FAILED, struct.pack(
                f"<BBQQII{len(event.message)}s",
                event.kind,
                event.bound,
                event.required_bytes,
                event.budget_bytes,
                event.plan_context_tokens,
                len(event.message),
                event.message,
            )
        case wire.StartEvent():
            return wire.FrameType.START, struct.pack(
                "<QIIIBBBI",
                event.request_id,
                event.lane,
                event.matched_prompt_tokens,
                event.prefix_tokens,
                event.state_source,
                event.lost_state,
                event.reuse_end,
                event.reuse_end_tokens,
            )
        case wire.PromptProgressEvent():
            return wire.FrameType.PROMPT_PROGRESS, struct.pack(
                "<QIQ", event.request_id, event.processed_tokens, event.elapsed_micros
            )
        case wire.TokensEvent():
            return wire.FrameType.TOKENS, struct.pack(
                f"<QII{len(event.tokens)}I",
                event.request_id,
                event.sequence_offset,
                len(event.tokens),
                *event.tokens,
            )
        case wire.MaskRequestEvent():
            return wire.FrameType.MASK_REQUEST, struct.pack(
                f"<QQII{len(event.simulation_tokens) + len(event.parents)}I",
                event.request_id,
                event.mask_request_id,
                event.words_per_mask,
                len(event.simulation_tokens),
                *event.simulation_tokens,
                *event.parents,
            )
        case wire.PixelsRequestEvent():
            return wire.FrameType.PIXELS_REQUEST, struct.pack(
                f"<QI{len(event.spans)}I",
                event.request_id,
                len(event.spans),
                *event.spans,
            )
        case wire.DoneEvent():
            return wire.FrameType.DONE, struct.pack(
                f"<QBBIIQQQIIIII{len(event.option_logits)}f",
                event.request_id,
                event.reason,
                event.bounded,
                event.prompt_tokens,
                event.completion_tokens,
                event.prefill_micros,
                event.decode_micros,
                event.wall_micros,
                event.deduplicated_tokens,
                event.drafted_tokens,
                event.accepted_draft_tokens,
                event.draft_cycles,
                len(event.option_logits),
                *event.option_logits,
            )
        case wire.ErrorEvent():
            return wire.FrameType.ERROR, struct.pack(
                f"<BBIQBIII{len(event.code)}s{len(event.message)}s",
                event.failure_class,
                event.retryable,
                event.retry_after_seconds,
                event.request_id,
                event.capacity_limit,
                event.fits_tokens,
                len(event.code),
                len(event.message),
                event.code,
                event.message,
            )
        case wire.StatusJsonEvent():
            return wire.FrameType.STATUS_JSON, _ID.pack(
                event.correlation_id
            ) + event.json
    raise TypeError(f"{type(event).__name__} is not an engine event")


def serialize_event(event: wire.EngineEvent) -> bytes:
    """Header and payload exactly as the engine writes them, without
    validation, so fakes can send the server invalid events."""
    frame_type, payload = _event_payload(event)
    return (
        _HEADER.pack(b"SPLH", wire.PROTOCOL_VERSION, frame_type, len(payload)) + payload
    )


def _words(payload: bytes, offset: int, count: int) -> tuple[int, ...]:
    return struct.unpack_from(f"<{count}I", payload, offset)


# The request flag whose frame carries its spans' frame counts before the adapter
# (server/protocol.py _SPAN_FRAMES); a span of two frames is a video's group,
# pooled 2x2 by the one tower that takes them, Muse Glimmer's.
_SPAN_FRAMES = 1 << 5
_VIDEO_POOL = 2


def _decode_request(payload: bytes, patch: int) -> wire.RequestFrame:
    (
        request_id,
        priority,
        constraint,
        absolute_deadline,
        remaining_deadline,
        max_output,
        prompt_count,
        span_count,
        *sampling,
        seed,
        score_count,
        generation_prompt_tokens,
        flags,
        salt_lo,
        salt_hi,
        thinking_tokens,
        thinking_end_count,
        thinking_also_ends,
        head_tokens,
        thinking_start_count,
        call_tag,
        call_mark,
        adapter_count,
        adapter_lease,
    ) = _REQUEST.unpack_from(payload)
    offset = _REQUEST.size
    prompt = array.array("I", payload[offset : offset + 4 * prompt_count])
    offset += 4 * prompt_count
    spans = []
    for index in range(span_count):
        (
            span_offset,
            tokens,
            grid_height,
            grid_width,
            content_height,
            content_width,
            digest_lo,
            digest_hi,
        ) = _IMAGE_SPAN.unpack_from(payload, offset + index * _IMAGE_SPAN.size)
        spans.append(
            wire.ImageSpan(
                span_offset,
                tokens,
                grid_height,
                grid_width,
                digest_lo,
                digest_hi,
                content_height,
                content_width,
                patch,
            )
        )
    spans = tuple(spans)
    offset += _IMAGE_SPAN.size * span_count
    scores = _words(payload, offset, score_count)
    thinking_end = _words(payload, offset + 4 * score_count, thinking_end_count)
    thinking_start = _words(
        payload,
        offset + 4 * (score_count + thinking_end_count),
        thinking_start_count,
    )
    has_span_frames = bool(flags & _SPAN_FRAMES)
    if has_span_frames:
        counts = _words(
            payload,
            offset + 4 * (score_count + thinking_end_count + thinking_start_count),
            span_count,
        )
        spans = tuple(
            replace(span, frames=count, pool=_VIDEO_POOL if count > 1 else 1)
            for span, count in zip(spans, counts, strict=True)
        )
        flags &= ~_SPAN_FRAMES
    return wire.RequestFrame(
        request_id,
        wire.RequestPriority(priority),
        absolute_deadline,
        remaining_deadline,
        max_output,
        prompt,
        wire.SamplingParameters(*sampling),
        seed,
        wire.ConstraintMode(constraint),
        spans,
        scores,
        generation_prompt_tokens,
        wire.RequestFlag(flags),
        salt_lo | salt_hi << 64,
        None
        if thinking_tokens == 0xFFFFFFFF
        else wire.ThinkingBudget(
            thinking_tokens, thinking_end, thinking_also_ends, thinking_start
        ),
        head_tokens,
        (call_tag, *_words(call_mark, 0, 4)),
        payload[
            offset
            + 4
            * (
                score_count
                + thinking_end_count
                + thinking_start_count
                + (span_count if has_span_frames else 0)
            ) :
        ][:adapter_count].decode("utf-8"),
        adapter_lease,
    )


def decode_client_frame(
    frame_type: int, payload: bytes, patch: int = 16
) -> wire.ClientMessage:
    """One client frame's message, read as the engine reads it but without
    checking the rules the server's encoder already enforced. patch is the
    side of an image's patch, the served tower's, which the engine knows and
    the frame does not state: Qwen's 16 pixels, Inkling's 20."""
    match frame_type:
        case wire.FrameType.REQUEST:
            return _decode_request(payload, patch)
        case wire.FrameType.CANCEL:
            return wire.CancelFrame(*_ID.unpack(payload))
        case wire.FrameType.MASK_RESPONSE:
            request_id, mask_request_id, count, forced_count = (
                _MASK_RESPONSE.unpack_from(payload)
            )
            mask = payload[_MASK_RESPONSE.size : _MASK_RESPONSE.size + 4 * count]
            forced = array.array("I")
            forced.frombytes(
                payload[_MASK_RESPONSE.size + 4 * count :][: 4 * forced_count]
            )
            return wire.MaskResponseFrame(
                request_id, mask_request_id, bytes(mask), tuple(forced)
            )
        case wire.FrameType.STATUS_REQUEST:
            return wire.StatusRequestFrame(*_ID.unpack(payload))
        case wire.FrameType.RELEASE_REQUEST:
            return wire.ReleaseRequestFrame(*_ID.unpack(payload))
        case wire.FrameType.STOP:
            return wire.StopFrame(*_ID.unpack(payload))
        case wire.FrameType.GPU_SHARE:
            return wire.GpuShareFrame(*_GPU_SHARE.unpack(payload))
        case wire.FrameType.ADAPTER_COMMAND:
            correlation, operation, name_len, path_len, lease, expiry, deadline = (
                struct.unpack_from("<QBIIQQQ", payload)
            )
            name = payload[41 : 41 + name_len].decode("utf-8")
            path = payload[41 + name_len : 41 + name_len + path_len].decode("utf-8")
            return wire.AdapterCommandFrame(
                correlation,
                wire.AdapterCommandKind(operation),
                name,
                path,
                lease,
                expiry,
                deadline,
            )
        case wire.FrameType.IMAGE_PIXELS:
            request_id, span = _IMAGE_PIXELS.unpack_from(payload)
            return wire.ImagePixelsFrame(
                request_id, span, bytes(payload[_IMAGE_PIXELS.size :])
            )
    raise ValueError(f"frame type {frame_type:#06x} is not a client frame")


class ClientFrameReader:
    """Splits the server's byte stream into client frames."""

    def __init__(self, patch: int = 16):
        self._buffer = bytearray()
        # The served tower's patch side (decode_client_frame).
        self._patch = patch

    def feed(self, data) -> list[tuple[wire.ClientMessage, bytes]]:
        """Each complete frame in what has arrived so far, as its message and
        its raw bytes."""
        self._buffer.extend(data)
        frames = []
        while len(self._buffer) >= wire.FRAME_HEADER_BYTES:
            magic, version, frame_type, payload_bytes = _HEADER.unpack_from(
                self._buffer
            )
            if (magic, version) != (b"SPLH", wire.PROTOCOL_VERSION):
                raise ValueError("client frame header is invalid")
            end = wire.FRAME_HEADER_BYTES + payload_bytes
            if len(self._buffer) < end:
                break
            raw = bytes(self._buffer[:end])
            del self._buffer[:end]
            frames.append(
                (
                    decode_client_frame(
                        frame_type, raw[wire.FRAME_HEADER_BYTES :], self._patch
                    ),
                    raw,
                )
            )
        return frames
