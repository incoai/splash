"""The native protocol's server side: encodes client frames, decodes engine events."""

from __future__ import annotations

import array
import hashlib
import math
import os
import struct
import sys
from dataclasses import dataclass, fields
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import TypeAlias

PROTOCOL_VERSION = 22
MAX_ADAPTER_NAME_BYTES = 128
MAX_ADAPTER_PATH_BYTES = 4096
# Magic, protocol version, frame type and payload length.
FRAME_HEADER_BYTES = 16
STATUS_SCHEMA_VERSION = 9
# Distinct option token ids per score-only request.
MIN_SCORE_TOKENS = 2
MAX_SCORE_TOKENS = 255
# Tokens that close a budgeted request's thinking.
MAX_THINKING_END_TOKENS = 64
# In percent of the time; must match the engine's.
LEAST_GPU_SHARE_PERCENT = 50
# Far above the pixels of the largest image.
MAX_FRAME_PAYLOAD_BYTES = 256 * 1024 * 1024
MAX_STATUS_JSON_BYTES = 32 * 1024 * 1024
MAX_ERROR_STRING_BYTES = 1024 * 1024
MAX_PROMPT_TOKENS = 1 << 20
MAX_TOKEN_BATCH = 4096
MAX_SIMULATION_TOKENS = 32
# The parent of a mask request's first simulation token, its tree's root.
NO_PARENT = 0xFFFFFFFF
# Pairs of a row and a token: after each row, as many tokens as a request simulates.
MAX_FORCED_WORDS = 2 * (MAX_SIMULATION_TOKENS + 1) * MAX_SIMULATION_TOKENS
# Per request, PDF pages among them. Nothing is sized by the count.
MAX_IMAGE_SPANS = 1024
MAX_MASK_WORDS = 1 << 20

_MAGIC = b"SPLH"
_HEADER = struct.Struct("<4sHHQ")
# Replay can update the integer deadlines without decoding sampling floats.
_REQUEST_HEAD = struct.Struct("<QBBQQ")
_REQUEST = struct.Struct(_REQUEST_HEAD.format + "IIIffIffffQIIIQQIIIIIIIIIIIQ")
_ADAPTER_COMMAND = struct.Struct("<QBIIQQQ")
_IMAGE_SPAN = struct.Struct("<IIIIIIQQ")
# Cancel and Stop: one request id.
_REQUEST_END = struct.Struct("<Q")
# Request id, mask request id, mask words, forced token words.
_MASK_RESPONSE = struct.Struct("<QQII")
# StatusRequest and ReleaseRequest: one correlation id.
_CORRELATION = struct.Struct("<Q")
# Correlation id, percent.
_GPU_SHARE = struct.Struct("<QI")
# Request id, span index; the pixels follow.
_IMAGE_PIXELS = struct.Struct("<QI")
# Concurrent requests, context, vision, vocabulary, mask rows, stop count.
_READY = struct.Struct("<IIBIII")
# Request, lane, matched prompt tokens, prefix tokens, state source, lost
# state, reuse end, reuse end tokens.
_START = struct.Struct("<QIIIBBBI")
_PROMPT_PROGRESS = struct.Struct("<QIQ")
_TOKENS = struct.Struct("<QII")
_MASK_REQUEST = struct.Struct("<QQII")
# Request id, span count; the span indices follow.
_PIXELS_REQUEST = struct.Struct("<QI")
_DONE = struct.Struct("<QBBIIQQQIIIII")
# Failure class, retryable, retry after, request, capacity limit, fits tokens,
# code bytes, message bytes.
_ERROR = struct.Struct("<BBIQBIII")
_STATUS_JSON = struct.Struct("<Q")
# Kind, bound, required bytes, budget bytes, plan context, message bytes.
_START_FAILED = struct.Struct("<BBQQII")
# Steps done, steps.
_WARMING = struct.Struct("<II")

assert (
    array.array("I").itemsize == 4
    and array.array("f").itemsize == 4
    and sys.byteorder == "little"
)
assert _HEADER.size == FRAME_HEADER_BYTES
assert _REQUEST.size == 154
assert _IMAGE_SPAN.size == 40
assert _READY.size == 21
assert _START.size == 27
assert _DONE.size == 62
assert _ERROR.size == 27
assert _STATUS_JSON.size == 8
assert _START_FAILED.size == 26
assert _WARMING.size == 8

REQUEST_FIXED_BYTES = _REQUEST.size


class FrameType(IntEnum):
    REQUEST = 0x0001
    CANCEL = 0x0002
    MASK_RESPONSE = 0x0003
    STATUS_REQUEST = 0x0004
    RELEASE_REQUEST = 0x0005
    STOP = 0x0006
    GPU_SHARE = 0x0007
    IMAGE_PIXELS = 0x0008
    ADAPTER_COMMAND = 0x0009

    READY = 0x0100
    START = 0x0101
    TOKENS = 0x0102
    MASK_REQUEST = 0x0103
    DONE = 0x0104
    ERROR = 0x0105
    STATUS_JSON = 0x0107
    PROMPT_PROGRESS = 0x0108
    START_FAILED = 0x0109
    WARMING = 0x010A
    PIXELS_REQUEST = 0x010B


# The frame types the engine sends; the others are the server's.
_EVENT_TYPES = frozenset(
    {
        FrameType.READY,
        FrameType.START,
        FrameType.TOKENS,
        FrameType.MASK_REQUEST,
        FrameType.DONE,
        FrameType.ERROR,
        FrameType.STATUS_JSON,
        FrameType.PROMPT_PROGRESS,
        FrameType.START_FAILED,
        FrameType.WARMING,
        FrameType.PIXELS_REQUEST,
    }
)


class FailureClass(IntEnum):
    REQUEST_ERROR = 1
    ENGINE_UNHEALTHY = 2
    PROTOCOL_FATAL = 3


# Issue codes travel by name; the values must match the engine's.
class IssueCode(IntEnum):
    NONE = 0
    BAD_MAGIC = 1
    UNSUPPORTED_VERSION = 2
    UNKNOWN_FRAME_TYPE = 3
    FRAME_TOO_LARGE = 4
    INVALID_PAYLOAD_LENGTH = 5
    TRUNCATED_FRAME = 6
    INVALID_REQUEST_ID = 7
    INVALID_ENUM_VALUE = 8
    INVALID_DEADLINE = 9
    INVALID_SAMPLING = 10
    INVALID_COUNT = 11
    INVALID_CONSTRAINT = 12
    INVALID_ERROR_CLASSIFICATION = 13
    LIMIT_EXCEEDED = 14
    INTEGER_OVERFLOW = 15
    ALLOCATION_FAILURE = 16


def frame_type_name(frame_type: FrameType) -> str:
    return frame_type.name.lower()


def failure_class_name(failure_class: FailureClass) -> str:
    return failure_class.name.lower()


def issue_code_name(code: IssueCode) -> str:
    return code.name.lower()


@dataclass(slots=True, frozen=True)
class ProtocolIssue:
    failure_class: FailureClass
    code: IssueCode
    request_id: int
    message: str

    def describe(self) -> str:
        result = (
            f"{failure_class_name(self.failure_class)}:{issue_code_name(self.code)}"
        )
        if self.request_id:
            result += f" request={self.request_id}"
        if self.message:
            result += f": {self.message}"
        return result


class ProtocolError(Exception):
    def __init__(self, issue: ProtocolIssue):
        self.issue = issue
        super().__init__(issue.describe())


class RequestPriority(IntEnum):
    FOREGROUND = 0
    NORMAL = 1
    BACKGROUND = 2


class ConstraintMode(IntEnum):
    NONE = 0
    TOKEN_MASK = 1


class RequestFlag(IntFlag):
    # Never select the model's stop tokens. Unconstrained generation only.
    IGNORE_END_OF_SEQUENCE = 1 << 0
    # Report the prompt's progress while it prefills.
    RETURN_PROGRESS = 1 << 1
    # Never select stop tokens while the thinking is open. Needs a thinking
    # budget and unconstrained generation.
    STRICT_THINKING = 1 << 2
    # The model may open its thinking again after text, and the budget counts
    # every block. Needs a budget with a start.
    THINKING_RETURNS = 1 << 3
    # The thinking opens with a header whose token before the last names the
    # recipient. Needs THINKING_RETURNS and a start of at least 2 tokens.
    THINKING_HEADER = 1 << 4


# The flag the request frame sets itself when one of its image spans holds
# more than one frame: each span's frame count precedes the adapter name
# (runtime/engine/Protocol.hpp kSpanFramesFlag). Bit 4 is left to RequestFlag.
_SPAN_FRAMES = 1 << 5


@dataclass(slots=True, frozen=True)
class SamplingParameters:
    """The defaults are plain greedy selection, which score requests require.
    A top_k of 0 or past the vocabulary keeps every token; a min_p of 0 drops none."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_p: float = 0.0


SAMPLING_FIELDS: tuple[str, ...] = tuple(
    field.name for field in fields(SamplingParameters)
)


@dataclass(slots=True, frozen=True)
class ImageSpan:
    """One image, told apart in the cache by its digest, as placeholder ids are equal.
    Two frames are a video's temporal group: pixels back to back, one digest."""

    offset: int
    tokens: int
    grid_height: int
    grid_width: int
    digest_lo: int
    digest_hi: int
    content_height: int = 0
    content_width: int = 0
    patch: int = 16
    frames: int = 1
    pool: int = 1

    @property
    def pixel_bytes(self) -> int:
        return (
            self.grid_height
            * self.patch
            * self.grid_width
            * self.patch
            * 3
            * self.frames
        )


@dataclass(slots=True, frozen=True)
class ThinkingBudget:
    """After `tokens` thinking tokens the engine selects `end`, whose last closes the
    block, as `also_ends` does. `start`: what the model opens its thinking with."""

    tokens: int
    end: tuple[int, ...]
    also_ends: int
    start: tuple[int, ...] = ()


# What the frame of a request without a budget holds in its place.
_NO_THINKING_BUDGET = ThinkingBudget(tokens=0xFFFFFFFF, end=(), also_ends=0)

_CALL_MARK_TOKENS = 4
_ANY_TOKEN = 0xFFFFFFFF


def call_opening(tag=None, mark=()):
    """A request's call_opening: the token of a call's tag, and the first tokens of what
    then only a call holds."""
    mark = tuple(mark[:_CALL_MARK_TOKENS])
    padding = (_ANY_TOKEN,) * (_CALL_MARK_TOKENS - len(mark))
    return (_ANY_TOKEN if tag is None else tag, *padding, *mark)


@dataclass(slots=True, frozen=True)
class RequestFrame:
    request_id: int
    priority: RequestPriority
    absolute_deadline_unix_micros: int
    remaining_deadline_micros: int
    logical_max_output_tokens: int
    # uint32 words ("I"), which the frame copies as they are.
    prompt_tokens: array.array
    sampling: SamplingParameters
    seed: int
    constraint: ConstraintMode
    # Sorted and non-overlapping; the pixels follow when the engine asks for them.
    image_spans: tuple[ImageSpan, ...]
    # Option token ids for score-only requests; empty means ordinary generation.
    score_tokens: tuple[int, ...]
    # Trailing prompt tokens of the chat template's generation prompt; 0 if unknown.
    # It must leave at least one prompt token.
    generation_prompt_tokens: int
    flags: RequestFlag
    # The request's cache_salt hashed to 128 bits; 0 without one.
    cache_salt: int
    thinking_budget: ThinkingBudget | None = None
    # Where the system prompt and tools end; 0 without them. It must leave at
    # least one prompt token.
    head_tokens: int = 0
    # The engine keeps the reply's state before its first call.
    call_opening: tuple[int, ...] = call_opening()
    adapter: str = ""
    adapter_lease: int = 0


class AdapterCommandKind(IntEnum):
    LIST = 0
    REGISTER = 1
    UNLOAD = 2
    PIN = 3
    RELEASE = 4
    COMMIT = 5
    ABORT = 6


@dataclass(slots=True, frozen=True)
class AdapterCommandFrame:
    correlation_id: int
    operation: AdapterCommandKind
    name: str = ""
    path: str = ""
    lease: int = 0
    expiry_unix_micros: int = 0
    deadline_unix_micros: int = 0


@dataclass(slots=True, frozen=True)
class CancelFrame:
    request_id: int


@dataclass(slots=True, frozen=True)
class StopFrame:
    """A client stop condition matched: completes the request, or cancels it before
    its first token. A Done frame still ends it."""

    request_id: int


@dataclass(slots=True, frozen=True)
class MaskResponseFrame:
    request_id: int
    mask_request_id: int
    # Little-endian uint32 words, words_per_mask per mask row.
    mask_words: bytes
    # (mask row, forced token) pairs, rows ascending; the engine refuses more
    # than mask_rows - 1 tokens a row.
    forced_tokens: tuple[int, ...]


@dataclass(slots=True, frozen=True)
class StatusRequestFrame:
    correlation_id: int


@dataclass(slots=True, frozen=True)
class ReleaseRequestFrame:
    """Give the weights back now if the engine is idle; a status JSON answers it."""

    correlation_id: int


@dataclass(slots=True, frozen=True)
class ImagePixelsFrame:
    request_id: int
    span: int
    pixels: bytes


@dataclass(slots=True, frozen=True)
class GpuShareFrame:
    """Set the GPU share in percent; a status JSON answers it."""

    correlation_id: int
    percent: int


# Sent before Ready: once as the warm-up begins, then as each step ends.
@dataclass(slots=True, frozen=True)
class WarmingEvent:
    # Includes the steps memory kept from running.
    steps_done: int
    steps: int


@dataclass(slots=True, frozen=True)
class ReadyEvent:
    max_concurrent_requests: int
    # What this start serves; a relaunch may serve less than the first engine did.
    max_context_tokens: int
    # False for a model serving without vision.
    vision: bool
    # mask_rows: the rows of one mask request, before the anchor and after each
    # of a verify block's rows.
    vocabulary_size: int
    mask_rows: int
    stop_token_ids: tuple[int, ...]
    # Holds the replies' tokens for the persistent cache; None without one.
    replies_file: Path | None = None


# Where the state a request resumes from was. The values must match the engine's.
class StateSource(IntEnum):
    NONE = 0
    MEMORY = 1
    DISK = 2


class ReuseEnd(IntEnum):
    """Why a start reused no more of the cache."""

    NOTHING_MATCHED = 0
    PREFIX_END = 1
    KV_WITHOUT_STATE = 2
    DISK_READ_FAILED = 3


@dataclass(slots=True, frozen=True)
class StartEvent:
    request_id: int
    lane: int
    # matched_prompt_tokens: the resumed state's; prefix_tokens: all whose KV
    # matched. lost_state: a deeper state is gone from both memory and disk.
    matched_prompt_tokens: int
    prefix_tokens: int = 0
    state_source: StateSource = StateSource.NONE
    lost_state: bool = False
    reuse_end: ReuseEnd = ReuseEnd.NOTHING_MATCHED
    reuse_end_tokens: int = 0


@dataclass(slots=True, frozen=True)
class PromptProgressEvent:
    request_id: int
    processed_tokens: int
    elapsed_micros: int


@dataclass(slots=True, frozen=True)
class TokensEvent:
    request_id: int
    sequence_offset: int
    tokens: tuple[int, ...]


@dataclass(slots=True, frozen=True)
class MaskRequestEvent:
    request_id: int
    mask_request_id: int
    words_per_mask: int
    simulation_tokens: tuple[int, ...]
    # The index of the token before each on its path, always a lower one; the
    # first token's is NO_PARENT.
    parents: tuple[int, ...]

    @property
    def mask_rows(self) -> int:
        """One row before the first simulated token and one after each token's path."""
        return len(self.simulation_tokens) + 1


@dataclass(slots=True, frozen=True)
class PixelsRequestEvent:
    """The engine asks for the pixels of these image spans, by index, ascending.
    The request starts once all of them have arrived."""

    request_id: int
    spans: tuple[int, ...]


class FinishReason(IntEnum):
    STOP = 0
    LENGTH = 1
    CANCELLED = 2


@dataclass(slots=True, frozen=True)
class DoneEvent:
    request_id: int
    reason: FinishReason
    prompt_tokens: int
    completion_tokens: int
    prefill_micros: int
    decode_micros: int
    wall_micros: int
    # Raw final-position logits in requested token order; empty for generation
    # and for failed or cancelled scoring.
    option_logits: tuple[float, ...]
    # Tokens past the cached prefix whose KV another request had computed.
    deduplicated_tokens: int = 0
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    draft_cycles: int = 0
    # A LENGTH end short of the request's own maximum, at a memory or SSD quota
    # bound of the engine.
    bounded: bool = False


class CapacityLimit(IntEnum):
    """What a request that cannot fit even alone lacked; NONE for any other failure."""

    NONE = 0
    MEMORY = 1
    IMAGE_MEMORY = 2
    CLOSED_DISK = 3
    DISK_QUOTA = 4
    DISK_SPACE = 5


@dataclass(slots=True, frozen=True)
class ErrorEvent:
    failure_class: FailureClass
    request_id: int
    retryable: bool
    code: bytes
    message: bytes
    # For a retryable request error: seconds until a retry may succeed.
    retry_after_seconds: int = 0
    # For a request that cannot fit even alone: what it lacked, and the most
    # prompt tokens that fit now, 0 if unknown.
    capacity_limit: CapacityLimit = CapacityLimit.NONE
    fits_tokens: int = 0


# The JSON is opaque to the transport: the document carries its own schema_version.
@dataclass(slots=True, frozen=True)
class StatusJsonEvent:
    correlation_id: int
    json: bytes


# The values must match the engine's.
class StartFailureKind(IntEnum):
    INTERNAL = 0
    HOST_MEMORY = 1
    DRIVER_ALLOCATION = 2
    MEMORY_BUDGET = 3
    CONTEXT_BUDGET = 4
    CONFIGURATION = 5
    MODEL = 6
    DEVICE = 7
    # Another process holds the GPU memory the model needs; a retry would take
    # it from that process.
    COMMAND_MEMORY = 8


# What bounds a shortfall: the Mac's Metal budget, --max-memory, or the SSD
# cache's room for spilled KV.
class ShortfallBound(IntEnum):
    DEVICE_MEMORY = 0
    MAX_MEMORY = 1
    DISK = 2


# Sent in place of Ready. The shortfall is all zero except for MEMORY_BUDGET
# (bytes) and CONTEXT_BUDGET (context).
@dataclass(slots=True, frozen=True)
class StartFailedEvent:
    kind: StartFailureKind
    bound: ShortfallBound
    required_bytes: int
    budget_bytes: int
    plan_context_tokens: int
    message: bytes


ClientMessage: TypeAlias = (
    RequestFrame
    | CancelFrame
    | MaskResponseFrame
    | StatusRequestFrame
    | ReleaseRequestFrame
    | StopFrame
    | GpuShareFrame
    | ImagePixelsFrame
    | AdapterCommandFrame
)
EngineEvent: TypeAlias = (
    ReadyEvent
    | StartEvent
    | PromptProgressEvent
    | TokensEvent
    | MaskRequestEvent
    | DoneEvent
    | ErrorEvent
    | StatusJsonEvent
    | StartFailedEvent
    | WarmingEvent
    | PixelsRequestEvent
)


# How long the server and the engine wait for each other, in milliseconds.
# Both sides must use the same values.
@dataclass(slots=True, frozen=True)
class Supervision:
    command_timeout_ms: int
    loop_stall_ms: int
    stop_ms: int
    probation_ms: int
    start_retry_window_ms: int
    mask_wait_ms: int


SUPERVISION = Supervision(
    command_timeout_ms=120_000,
    loop_stall_ms=30_000,
    stop_ms=15_000,
    probation_ms=60_000,
    start_retry_window_ms=30_000,
    mask_wait_ms=5_000,
)


@dataclass(slots=True, frozen=True)
class Frame:
    type: FrameType
    payload: bytes


@dataclass(slots=True, frozen=True)
class ParseStep:
    consumed_bytes: int = 0
    frame: Frame | None = None
    issue: ProtocolIssue | None = None


def _issue(
    failure_class: FailureClass,
    code: IssueCode,
    message: str,
    request_id: int = 0,
) -> ProtocolIssue:
    return ProtocolIssue(failure_class, code, request_id, message)


def _fail(
    failure_class: FailureClass,
    code: IssueCode,
    message: str,
    request_id: int = 0,
) -> None:
    raise ProtocolError(_issue(failure_class, code, message, request_id))


def _fatal(code: IssueCode, message: str, request_id: int = 0) -> None:
    """An engine event that breaks the protocol: the stream is not trusted."""
    _fail(FailureClass.PROTOCOL_FATAL, code, message, request_id)


def _fail_request(code: IssueCode, message: str, request_id: int = 0) -> None:
    """Without a request to answer for, the error fails the stream."""
    _fail(
        FailureClass.REQUEST_ERROR if request_id else FailureClass.PROTOCOL_FATAL,
        code,
        message,
        request_id,
    )


def _allocation_issue(message: str) -> ProtocolIssue:
    return _issue(FailureClass.ENGINE_UNHEALTHY, IssueCode.ALLOCATION_FAILURE, message)


def _payload_bounds(frame_type: FrameType) -> tuple[int, int]:
    match frame_type:
        case FrameType.REQUEST:
            bounds = (_REQUEST.size, MAX_FRAME_PAYLOAD_BYTES)
        case FrameType.CANCEL | FrameType.STOP:
            bounds = (_REQUEST_END.size, _REQUEST_END.size)
        case FrameType.MASK_RESPONSE:
            bounds = (
                _MASK_RESPONSE.size,
                _MASK_RESPONSE.size + (MAX_MASK_WORDS + MAX_FORCED_WORDS) * 4,
            )
        case FrameType.STATUS_REQUEST | FrameType.RELEASE_REQUEST:
            bounds = (_CORRELATION.size, _CORRELATION.size)
        case FrameType.GPU_SHARE:
            bounds = (_GPU_SHARE.size, _GPU_SHARE.size)
        case FrameType.ADAPTER_COMMAND:
            bounds = (
                _ADAPTER_COMMAND.size,
                _ADAPTER_COMMAND.size + MAX_ADAPTER_NAME_BYTES + MAX_ADAPTER_PATH_BYTES,
            )
        case FrameType.IMAGE_PIXELS:
            # The engine checks the exact size: the frame does not name the patch side.
            bounds = (_IMAGE_PIXELS.size + 1, MAX_FRAME_PAYLOAD_BYTES)
        case FrameType.READY:
            # The number of stop tokens is not limited here.
            bounds = (_READY.size, MAX_FRAME_PAYLOAD_BYTES)
        case FrameType.PROMPT_PROGRESS:
            bounds = (_PROMPT_PROGRESS.size, _PROMPT_PROGRESS.size)
        case FrameType.START:
            bounds = (_START.size, _START.size)
        case FrameType.TOKENS:
            bounds = (_TOKENS.size, _TOKENS.size + MAX_TOKEN_BATCH * 4)
        case FrameType.MASK_REQUEST:
            # A token and its parent each.
            bounds = (
                _MASK_REQUEST.size,
                _MASK_REQUEST.size + MAX_SIMULATION_TOKENS * 8,
            )
        case FrameType.DONE:
            bounds = (_DONE.size, _DONE.size + MAX_SCORE_TOKENS * 4)
        case FrameType.ERROR:
            bounds = (_ERROR.size, _ERROR.size + MAX_ERROR_STRING_BYTES * 2)
        case FrameType.STATUS_JSON:
            bounds = (_STATUS_JSON.size, _STATUS_JSON.size + MAX_STATUS_JSON_BYTES)
        case FrameType.START_FAILED:
            bounds = (_START_FAILED.size, _START_FAILED.size + MAX_ERROR_STRING_BYTES)
        case FrameType.WARMING:
            bounds = (_WARMING.size, _WARMING.size)
        case FrameType.PIXELS_REQUEST:
            bounds = (
                _PIXELS_REQUEST.size + 4,
                _PIXELS_REQUEST.size + MAX_IMAGE_SPANS * 4,
            )
    return bounds[0], min(bounds[1], MAX_FRAME_PAYLOAD_BYTES)


def _payload_length_issue(
    frame_type: FrameType, payload_bytes: int
) -> ProtocolIssue | None:
    minimum, maximum = _payload_bounds(frame_type)
    if payload_bytes > maximum:
        return _issue(
            FailureClass.PROTOCOL_FATAL,
            IssueCode.FRAME_TOO_LARGE,
            f"{frame_type_name(frame_type)} payload length {payload_bytes} "
            f"exceeds its safe limit {maximum}",
        )
    if payload_bytes < minimum:
        return _issue(
            FailureClass.PROTOCOL_FATAL,
            IssueCode.INVALID_PAYLOAD_LENGTH,
            f"{frame_type_name(frame_type)} payload length {payload_bytes} "
            f"is below its required minimum {minimum}",
        )
    return None


def _frame(frame_type: FrameType, payload_bytes: int, request_id: int = 0) -> bytearray:
    """A frame's header, in a buffer sized for the payload written after it. The engine
    ends the stream at a length out of bounds, so here one is the request's error."""
    if issue := _payload_length_issue(frame_type, payload_bytes):
        _fail_request(issue.code, issue.message, request_id)
    frame = bytearray(FRAME_HEADER_BYTES + payload_bytes)
    _HEADER.pack_into(
        frame, 0, _MAGIC, PROTOCOL_VERSION, int(frame_type), payload_bytes
    )
    return frame


def _u64(value: object, label: str) -> int:
    if type(value) is not int or not 0 <= value <= 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"{label} must be an integer in [0, 18446744073709551615]")
    return value


def _enum_value(value: object, enum_type: type[IntEnum], label: str) -> IntEnum:
    if isinstance(value, bool):
        raise ValueError(f"{label} is not defined by native protocol")
    try:
        return enum_type(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} is not defined by native protocol") from error


def _utf8(value: object, maximum: int, label: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{label} must be UTF-8") from error
    if len(encoded) > maximum:
        raise ValueError(f"{label} exceeds its byte limit")
    return encoded


def _adapter_command_frame(command: AdapterCommandFrame) -> bytearray:
    try:
        correlation = _u64(command.correlation_id, "adapter correlation id")
        operation = _enum_value(
            command.operation, AdapterCommandKind, "adapter operation"
        )
        name = _utf8(command.name, MAX_ADAPTER_NAME_BYTES, "adapter name")
        path = _utf8(command.path, MAX_ADAPTER_PATH_BYTES, "adapter path")
        lease = _u64(command.lease, "adapter lease")
        expiry = _u64(command.expiry_unix_micros, "adapter lease expiry")
        deadline = _u64(command.deadline_unix_micros, "adapter command deadline")
        if (
            (operation == AdapterCommandKind.LIST and deadline)
            or (operation != AdapterCommandKind.LIST and not deadline)
            or operation == AdapterCommandKind.LIST
            and (name or path or lease or expiry)
            or operation == AdapterCommandKind.UNLOAD
            and (not name or path or lease or expiry)
            or operation == AdapterCommandKind.REGISTER
            and (not name or not path or expiry)
            or operation == AdapterCommandKind.PIN
            and (path or not lease or not expiry)
            or operation
            in (
                AdapterCommandKind.RELEASE,
                AdapterCommandKind.COMMIT,
                AdapterCommandKind.ABORT,
            )
            and (name or path or not lease or expiry)
        ):
            raise ValueError("invalid adapter command strings")
    except ValueError as error:
        _fail_request(IssueCode.INVALID_COUNT, str(error))
    frame = _frame(
        FrameType.ADAPTER_COMMAND, _ADAPTER_COMMAND.size + len(name) + len(path)
    )
    _ADAPTER_COMMAND.pack_into(
        frame,
        FRAME_HEADER_BYTES,
        correlation,
        int(operation),
        len(name),
        len(path),
        lease,
        expiry,
        deadline,
    )
    frame[FRAME_HEADER_BYTES + _ADAPTER_COMMAND.size :] = name + path
    return frame


def _fixed_frame(
    frame_type: FrameType, layout: struct.Struct, *values: int
) -> bytearray:
    """A frame of fixed fields alone."""
    frame = _frame(frame_type, layout.size)
    layout.pack_into(frame, FRAME_HEADER_BYTES, *values)
    return frame


def _request_frame(request: RequestFrame) -> bytearray:
    """The whole frame in one buffer: a prompt can hold a million tokens."""
    prompt, spans = request.prompt_tokens, request.image_spans
    thinking = request.thinking_budget or _NO_THINKING_BUDGET
    scores = array.array("I", request.score_tokens)
    end, start = array.array("I", thinking.end), array.array("I", thinking.start)
    frames = (
        array.array("I", (span.frames for span in spans))
        if any(span.frames != 1 for span in spans)
        else array.array("I")
    )
    try:
        adapter = _utf8(request.adapter, MAX_ADAPTER_NAME_BYTES, "adapter name")
        lease = _u64(request.adapter_lease, "adapter lease")
        if adapter and lease:
            raise ValueError("adapter lease and name are mutually exclusive")
    except ValueError as error:
        _fail_request(IssueCode.LIMIT_EXCEEDED, str(error), request.request_id)
    prompt_offset = FRAME_HEADER_BYTES + _REQUEST.size
    spans_offset = prompt_offset + 4 * len(prompt)
    scores_offset = spans_offset + _IMAGE_SPAN.size * len(spans)
    end_offset = scores_offset + 4 * len(scores)
    start_offset = end_offset + 4 * len(end)
    frames_offset = start_offset + 4 * len(start)
    adapter_offset = frames_offset + 4 * len(frames)
    payload_bytes = adapter_offset + len(adapter) - FRAME_HEADER_BYTES
    frame = _frame(FrameType.REQUEST, payload_bytes, request.request_id)
    _REQUEST.pack_into(
        frame,
        FRAME_HEADER_BYTES,
        request.request_id,
        int(request.priority),
        int(request.constraint),
        request.absolute_deadline_unix_micros,
        request.remaining_deadline_micros,
        request.logical_max_output_tokens,
        len(prompt),
        len(spans),
        *(getattr(request.sampling, name) for name in SAMPLING_FIELDS),
        request.seed,
        len(scores),
        request.generation_prompt_tokens,
        int(request.flags) | (_SPAN_FRAMES if frames else 0),
        request.cache_salt & 0xFFFFFFFFFFFFFFFF,
        request.cache_salt >> 64,
        thinking.tokens,
        len(end),
        thinking.also_ends,
        request.head_tokens,
        len(start),
        *request.call_opening,
        len(adapter),
        lease,
    )
    for index, span in enumerate(spans):
        _IMAGE_SPAN.pack_into(
            frame,
            spans_offset + index * _IMAGE_SPAN.size,
            span.offset,
            span.tokens,
            span.grid_height,
            span.grid_width,
            span.content_height,
            span.content_width,
            span.digest_lo,
            span.digest_hi,
        )
    # A bytearray copies a slice assignment's source first; its view does not.
    with memoryview(frame) as view:
        view[prompt_offset:spans_offset] = memoryview(prompt).cast("B")
        view[scores_offset:end_offset] = memoryview(scores).cast("B")
        view[end_offset:start_offset] = memoryview(end).cast("B")
        view[start_offset:frames_offset] = memoryview(start).cast("B")
        view[frames_offset:adapter_offset] = memoryview(frames).cast("B")
        view[adapter_offset:] = adapter
    return frame


def _mask_response_frame(response: MaskResponseFrame) -> bytearray:
    mask, forced = response.mask_words, array.array("I", response.forced_tokens)
    mask_offset = FRAME_HEADER_BYTES + _MASK_RESPONSE.size
    forced_offset = mask_offset + len(mask)
    payload_bytes = forced_offset + 4 * len(forced) - FRAME_HEADER_BYTES
    frame = _frame(FrameType.MASK_RESPONSE, payload_bytes, response.request_id)
    _MASK_RESPONSE.pack_into(
        frame,
        FRAME_HEADER_BYTES,
        response.request_id,
        response.mask_request_id,
        len(mask) // 4,
        len(forced),
    )
    frame[mask_offset:forced_offset] = mask
    frame[forced_offset:] = forced.tobytes()
    return frame


def _image_pixels_frame(pixels: ImagePixelsFrame) -> bytearray:
    payload_bytes = _IMAGE_PIXELS.size + len(pixels.pixels)
    frame = _frame(FrameType.IMAGE_PIXELS, payload_bytes, pixels.request_id)
    _IMAGE_PIXELS.pack_into(frame, FRAME_HEADER_BYTES, pixels.request_id, pixels.span)
    with memoryview(frame) as view:
        view[FRAME_HEADER_BYTES + _IMAGE_PIXELS.size :] = pixels.pixels
    return frame


# What may differ between a request and its retry; the seed is random unless
# the client sets it.
_UNFINGERPRINTED = frozenset(
    {
        "request_id",
        "priority",
        "absolute_deadline_unix_micros",
        "remaining_deadline_micros",
        "seed",
        "adapter_lease",
    }
)
_TOKEN_FIELDS = frozenset({"prompt_tokens", "score_tokens"})


def request_fingerprint(request: RequestFrame, *, adapter_version: str = "") -> bytes:
    """The SHA-256 of what a request asks the engine, which its retries share:
    use the pinned adapter version, not its transient lease."""
    digest = hashlib.sha256()
    if adapter_version:
        digest.update(f"adapter_version:{adapter_version!r};".encode())
    for field in fields(RequestFrame):
        if field.name in _UNFINGERPRINTED:
            continue
        value = getattr(request, field.name)
        if field.name in _TOKEN_FIELDS:
            digest.update(f"{field.name}:{len(value)}:".encode())
            digest.update(array.array("I", value))
        else:
            digest.update(f"{field.name}:{value!r};".encode())
    return digest.digest()


def serialize_message(message: ClientMessage) -> bytearray:
    """A client frame. The engine checks what it says, and refuses it with an Error event;
    here fails only what no frame can hold."""
    try:
        if isinstance(message, RequestFrame):
            return _request_frame(message)
        if isinstance(message, CancelFrame):
            return _fixed_frame(FrameType.CANCEL, _REQUEST_END, message.request_id)
        if isinstance(message, MaskResponseFrame):
            return _mask_response_frame(message)
        if isinstance(message, StatusRequestFrame):
            return _fixed_frame(
                FrameType.STATUS_REQUEST, _CORRELATION, message.correlation_id
            )
        if isinstance(message, ReleaseRequestFrame):
            return _fixed_frame(
                FrameType.RELEASE_REQUEST, _CORRELATION, message.correlation_id
            )
        if isinstance(message, StopFrame):
            return _fixed_frame(FrameType.STOP, _REQUEST_END, message.request_id)
        if isinstance(message, GpuShareFrame):
            return _fixed_frame(
                FrameType.GPU_SHARE, _GPU_SHARE, message.correlation_id, message.percent
            )
        if isinstance(message, ImagePixelsFrame):
            return _image_pixels_frame(message)
        if isinstance(message, AdapterCommandFrame):
            return _adapter_command_frame(message)
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while serializing a client frame")
        ) from error
    except (OverflowError, TypeError, ValueError, struct.error) as error:
        request_id = getattr(message, "request_id", 0)
        _fail_request(IssueCode.LIMIT_EXCEEDED, str(error), request_id)
    _fail(
        FailureClass.PROTOCOL_FATAL,
        IssueCode.UNKNOWN_FRAME_TYPE,
        "message is not a native protocol client message",
    )


def _checked_frame(frame: Frame) -> tuple[FrameType, bytes]:
    try:
        frame_type = FrameType(frame.type)
    except (TypeError, ValueError) as error:
        raise ProtocolError(
            _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.UNKNOWN_FRAME_TYPE,
                "frame type is not defined by native protocol",
            )
        ) from error
    if type(frame.payload) is not bytes:
        _fatal(IssueCode.INVALID_PAYLOAD_LENGTH, "frame payload must be bytes")
    if issue := _payload_length_issue(frame_type, len(frame.payload)):
        raise ProtocolError(issue)
    return frame_type, frame.payload


def serialize_frame(frame: Frame) -> bytes:
    """Serialize a validated low-level frame with a strict runtime header."""

    frame_type, payload = _checked_frame(frame)
    try:
        return (
            _HEADER.pack(_MAGIC, PROTOCOL_VERSION, int(frame_type), len(payload))
            + payload
        )
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while serializing protocol frame")
        ) from error


def refresh_request_deadline(frame: bytes, now_unix_micros: int) -> bytes:
    """Set a REQUEST frame's absolute deadline to now plus its budget; leave others.
    Repack only the integer head: repacking a signaling NaN would change its bits."""
    if len(frame) < _HEADER.size + _REQUEST.size:
        return frame
    _, _, frame_type, _ = _HEADER.unpack_from(frame)
    if frame_type != FrameType.REQUEST:
        return frame
    request_id, priority, constraint, _, remaining = _REQUEST_HEAD.unpack_from(
        frame, _HEADER.size
    )
    head = _REQUEST_HEAD.pack(
        request_id,
        priority,
        constraint,
        min(now_unix_micros + remaining, 0xFFFFFFFFFFFFFFFF),
        remaining,
    )
    return frame[: _HEADER.size] + head + frame[_HEADER.size + _REQUEST_HEAD.size :]


def _tail(
    payload: bytes, offset: int, count: int, code: str, label: str, request_id: int
) -> tuple:
    """The ``count`` words (``I``) or floats (``f``) that end an event payload."""
    if len(payload) - offset != count * 4:
        _fatal(
            IssueCode.INVALID_PAYLOAD_LENGTH,
            f"{label} count does not match the binary event payload",
            request_id,
        )
    values = array.array(code)
    values.frombytes(payload[offset:])
    return tuple(values)


def _decode_event(frame: Frame) -> EngineEvent:
    frame_type, payload = _checked_frame(frame)
    if frame_type is FrameType.WARMING:
        steps_done, steps = _WARMING.unpack(payload)
        if not steps or steps_done > steps:
            _fatal(IssueCode.INVALID_COUNT, "warming steps are invalid")
        return WarmingEvent(steps_done, steps)
    if frame_type is FrameType.READY:
        concurrent, context, vision, vocabulary, rows, stop_count = _READY.unpack_from(
            payload
        )
        stops_end = _READY.size + stop_count * 4
        stops = _tail(
            payload[:stops_end], _READY.size, stop_count, "I", "stop token", 0
        )
        if vision > 1:
            _fatal(IssueCode.INVALID_ENUM_VALUE, "ready vision must be a boolean")
        if not concurrent or not context or not vocabulary or not rows or not stops:
            _fatal(
                IssueCode.INVALID_COUNT,
                "ready event capacities and stop tokens must be non-zero",
            )
        if max(stops) >= vocabulary:
            _fatal(
                IssueCode.INVALID_COUNT,
                "ready event stop token is outside the vocabulary",
            )
        replies_file = os.fsdecode(payload[stops_end:])
        return ReadyEvent(
            concurrent,
            context,
            bool(vision),
            vocabulary,
            rows,
            stops,
            Path(replies_file) if replies_file else None,
        )
    if frame_type is FrameType.START_FAILED:
        kind, bound, required, budget, plan_context, message_bytes = (
            _START_FAILED.unpack_from(payload)
        )
        if message_bytes != len(payload) - _START_FAILED.size:
            _fatal(
                IssueCode.INVALID_PAYLOAD_LENGTH,
                "start failure message length does not match the frame payload",
            )
        try:
            kind = StartFailureKind(kind)
            bound = ShortfallBound(bound)
        except ValueError:
            _fatal(
                IssueCode.INVALID_ENUM_VALUE, "start failure kind or bound is invalid"
            )
        return StartFailedEvent(
            kind, bound, required, budget, plan_context, payload[_START_FAILED.size :]
        )
    if frame_type is FrameType.START:
        request_id, lane, matched, prefix, source, lost, end, end_tokens = (
            _START.unpack(payload)
        )
        if not request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID, "start event request id must be non-zero"
            )
        if source > max(StateSource) or lost > 1 or end > max(ReuseEnd):
            _fatal(
                IssueCode.INVALID_ENUM_VALUE,
                "start state source, lost state or reuse end is invalid",
                request_id,
            )
        return StartEvent(
            request_id,
            lane,
            matched,
            prefix,
            StateSource(source),
            bool(lost),
            ReuseEnd(end),
            end_tokens,
        )
    if frame_type is FrameType.PROMPT_PROGRESS:
        request_id, processed, elapsed = _PROMPT_PROGRESS.unpack(payload)
        if not request_id or processed > MAX_PROMPT_TOKENS:
            _fatal(
                IssueCode.INVALID_COUNT,
                "prompt progress id or token count is invalid",
                request_id,
            )
        return PromptProgressEvent(request_id, processed, elapsed)
    if frame_type is FrameType.TOKENS:
        request_id, offset, count = _TOKENS.unpack_from(payload)
        tokens = _tail(payload, _TOKENS.size, count, "I", "token", request_id)
        if not request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID, "tokens event request id must be non-zero"
            )
        if not tokens:
            _fatal(
                IssueCode.LIMIT_EXCEEDED, "tokens event carries no token", request_id
            )
        if offset + len(tokens) > 0xFFFFFFFF:
            _fatal(
                IssueCode.INTEGER_OVERFLOW,
                "tokens event sequence range overflows uint32",
                request_id,
            )
        return TokensEvent(request_id, offset, tokens)
    if frame_type is FrameType.MASK_REQUEST:
        request_id, mask_request_id, words_per_mask, count = _MASK_REQUEST.unpack_from(
            payload
        )
        values = _tail(
            payload, _MASK_REQUEST.size, 2 * count, "I", "simulation token", request_id
        )
        tokens, parents = values[:count], values[count:]
        if not request_id or not mask_request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID,
                "mask request ids must be non-zero",
                request_id,
            )
        # The first token is the tree's root, and every other follows one before it.
        if parents and (
            parents[0] != NO_PARENT
            or any(parent >= row for row, parent in enumerate(parents) if row)
        ):
            _fatal(
                IssueCode.INVALID_CONSTRAINT,
                "mask request tokens are not a tree whose parents come first",
                request_id,
            )
        if not words_per_mask:
            _fatal(
                IssueCode.INVALID_COUNT,
                "mask request dimensions are invalid",
                request_id,
            )
        if words_per_mask * (len(tokens) + 1) > MAX_MASK_WORDS:
            _fatal(
                IssueCode.LIMIT_EXCEEDED,
                "mask request output would exceed the mask limit",
                request_id,
            )
        return MaskRequestEvent(
            request_id, mask_request_id, words_per_mask, tokens, parents
        )
    if frame_type is FrameType.PIXELS_REQUEST:
        request_id, count = _PIXELS_REQUEST.unpack_from(payload)
        spans = _tail(
            payload, _PIXELS_REQUEST.size, count, "I", "pixels request span", request_id
        )
        if not request_id:
            _fatal(IssueCode.INVALID_REQUEST_ID, "pixels request id must be non-zero")
        if any(later <= earlier for earlier, later in zip(spans, spans[1:])):
            _fatal(
                IssueCode.INVALID_COUNT,
                "pixels request spans must be ascending and distinct",
                request_id,
            )
        return PixelsRequestEvent(request_id, spans)
    if frame_type is FrameType.DONE:
        (
            request_id,
            reason,
            bounded,
            *counts,
            deduplicated,
            drafted,
            accepted,
            cycles,
            logit_count,
        ) = _DONE.unpack_from(payload)
        logits = _tail(
            payload, _DONE.size, logit_count, "f", "option logit", request_id
        )
        try:
            reason = FinishReason(reason)
        except ValueError:
            _fatal(
                IssueCode.INVALID_ENUM_VALUE,
                "done finish reason is invalid",
                request_id,
            )
        if not request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID, "done event request id must be non-zero"
            )
        if bounded > 1 or (bounded and reason is not FinishReason.LENGTH):
            _fatal(
                IssueCode.INVALID_ENUM_VALUE,
                "only a length-finished done event is bounded",
                request_id,
            )
        event = DoneEvent(
            request_id,
            reason,
            *counts,
            logits,
            deduplicated,
            drafted,
            accepted,
            cycles,
            bool(bounded),
        )
        # Each cycle verified at least one drafted token and accepted at most all.
        if accepted > drafted or cycles > drafted or (drafted and not cycles):
            _fatal(
                IssueCode.INVALID_COUNT,
                "done speculative counts are inconsistent",
                request_id,
            )
        if logits and (
            len(logits) < MIN_SCORE_TOKENS
            or not all(map(math.isfinite, logits))
            or reason is not FinishReason.STOP
            or event.completion_tokens
            or event.decode_micros
            or drafted
        ):
            _fatal(
                IssueCode.INVALID_COUNT,
                "scored done events need 2..255 finite logits, stop, and no "
                "completion or decode activity",
                request_id,
            )
        return event
    if frame_type is FrameType.ERROR:
        (
            failure,
            retryable,
            retry_after,
            request_id,
            limit,
            fits_tokens,
            code_bytes,
            message_bytes,
        ) = _ERROR.unpack_from(payload)
        if retryable > 1 or code_bytes + message_bytes != len(payload) - _ERROR.size:
            _fatal(
                IssueCode.INVALID_PAYLOAD_LENGTH,
                "error string lengths do not match the frame payload",
            )
        try:
            classification = FailureClass(failure)
        except ValueError:
            _fatal(
                IssueCode.INVALID_ERROR_CLASSIFICATION,
                "error event classification is invalid",
                request_id,
            )
        if (classification is FailureClass.REQUEST_ERROR) != bool(request_id):
            _fatal(
                IssueCode.INVALID_ERROR_CLASSIFICATION,
                "only request errors may carry a non-zero request id",
                request_id,
            )
        if (
            not code_bytes
            or code_bytes > MAX_ERROR_STRING_BYTES
            or message_bytes > MAX_ERROR_STRING_BYTES
        ):
            _fatal(
                IssueCode.LIMIT_EXCEEDED,
                "error code or message exceeds its safe limit",
                request_id,
            )
        if retry_after and not retryable:
            _fatal(
                IssueCode.INVALID_ERROR_CLASSIFICATION,
                "only a retryable error says when to retry",
                request_id,
            )
        if limit > max(CapacityLimit):
            _fatal(
                IssueCode.INVALID_ENUM_VALUE,
                "error event capacity limit is invalid",
                request_id,
            )
        if (limit and classification is not FailureClass.REQUEST_ERROR) or (
            fits_tokens and not limit
        ):
            _fatal(
                IssueCode.INVALID_ERROR_CLASSIFICATION,
                "only a request's capacity failure says what fits",
                request_id,
            )
        message_start = _ERROR.size + code_bytes
        return ErrorEvent(
            classification,
            request_id,
            bool(retryable),
            payload[_ERROR.size : message_start],
            payload[message_start:],
            retry_after,
            CapacityLimit(limit),
            fits_tokens,
        )
    if frame_type is FrameType.STATUS_JSON:
        (correlation_id,) = _STATUS_JSON.unpack_from(payload)
        json = payload[_STATUS_JSON.size :]
        if not json:
            _fatal(IssueCode.LIMIT_EXCEEDED, "status JSON is empty")
        return StatusJsonEvent(correlation_id, json)
    _fatal(IssueCode.UNKNOWN_FRAME_TYPE, "frame type is not a native protocol event")


def decode_frame(frame: Frame) -> EngineEvent:

    try:
        return _decode_event(frame)
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while decoding protocol message")
        ) from error


class FrameParser:
    """Incremental, one-frame-at-a-time parser of engine events."""

    def __init__(self):
        self._header = bytearray()
        self._reading_payload = False
        self._current_type = FrameType.READY
        self._expected_payload_bytes = 0
        self._payload = bytearray()
        self._terminal_issue: ProtocolIssue | None = None

    def _fail(self, consumed: int, issue: ProtocolIssue) -> ParseStep:
        self._terminal_issue = issue
        return ParseStep(consumed, issue=issue)

    def _reset_current_frame(self) -> None:
        self._header.clear()
        self._reading_payload = False
        self._expected_payload_bytes = 0
        self._payload.clear()

    def _parse_header(self) -> ProtocolIssue | None:
        magic, version, raw_type, payload_bytes = _HEADER.unpack(self._header)
        if magic != _MAGIC:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.BAD_MAGIC,
                "frame magic is not SPLH",
            )
        if version != PROTOCOL_VERSION:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.UNSUPPORTED_VERSION,
                "unsupported native protocol version",
            )
        if raw_type not in _EVENT_TYPES:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.UNKNOWN_FRAME_TYPE,
                "frame type is not a native protocol event",
            )
        self._current_type = FrameType(raw_type)
        if issue := _payload_length_issue(self._current_type, payload_bytes):
            return issue
        self._expected_payload_bytes = payload_bytes
        self._payload.clear()
        self._reading_payload = True
        return None

    def consume(self, data: bytes | bytearray | memoryview) -> ParseStep:
        """Consume up to one frame and report exactly how many bytes were used."""

        if self._terminal_issue:
            raise RuntimeError("frame parser used after it failed")
        view = memoryview(data)
        consumed = 0
        while consumed < len(view):
            if not self._reading_payload:
                count = min(
                    FRAME_HEADER_BYTES - len(self._header), len(view) - consumed
                )
                self._header.extend(view[consumed : consumed + count])
                consumed += count
                if len(self._header) < FRAME_HEADER_BYTES:
                    return ParseStep(consumed)
                if issue := self._parse_header():
                    return self._fail(consumed, issue)
                if not self._expected_payload_bytes:
                    frame = Frame(self._current_type, b"")
                    self._reset_current_frame()
                    return ParseStep(consumed, frame)

            needed = self._expected_payload_bytes - len(self._payload)
            count = min(needed, len(view) - consumed)
            try:
                self._payload.extend(view[consumed : consumed + count])
            except MemoryError:
                return self._fail(
                    consumed,
                    _allocation_issue(
                        "allocation failed while receiving frame payload"
                    ),
                )
            consumed += count
            if len(self._payload) == self._expected_payload_bytes:
                try:
                    payload = bytes(self._payload)
                except MemoryError:
                    return self._fail(
                        consumed,
                        _allocation_issue(
                            "allocation failed while publishing frame payload"
                        ),
                    )
                frame = Frame(self._current_type, payload)
                self._reset_current_frame()
                return ParseStep(consumed, frame)
        return ParseStep(consumed)

    def finish(self) -> ProtocolIssue | None:
        """Finish EOF processing, making any partial frame terminally fatal."""

        if self._terminal_issue:
            raise RuntimeError("frame parser used after it failed")
        if not self._header and not self._reading_payload:
            return None
        if not self._reading_payload:
            message = (
                f"stream ended after {len(self._header)} of "
                f"{FRAME_HEADER_BYTES} frame-header bytes"
            )
        else:
            message = (
                f"stream ended after {len(self._payload)} of "
                f"{self._expected_payload_bytes} "
                f"{frame_type_name(self._current_type)} payload bytes"
            )
        self._terminal_issue = _issue(
            FailureClass.PROTOCOL_FATAL,
            IssueCode.TRUNCATED_FRAME,
            message,
        )
        return self._terminal_issue
