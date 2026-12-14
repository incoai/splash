"""The server's side of the Splash native protocol.

It encodes client frames and decodes engine events; ``runtime/engine/
Protocol.*`` does the reverse. ``dev/tests/engine/protocol_golden.txt`` pins
the bytes both sides agree on.
"""

from __future__ import annotations

import array
import hashlib
import math
import struct
import sys
from dataclasses import dataclass, fields
from enum import IntEnum, IntFlag
from typing import TypeAlias

PROTOCOL_VERSION = 21
# A frame is its header, the magic, the protocol version, the frame type and
# the payload length, then the payload.
FRAME_HEADER_BYTES = 16
STATUS_SCHEMA_VERSION = 8
# Score-only requests carry 2..255 distinct option token ids and produce no
# generated tokens; a successful score DoneEvent returns one raw
# final-position logit per requested token, in request order.
MIN_SCORE_TOKENS = 2
MAX_SCORE_TOKENS = 255
# Maximum alternative logprobs per emitted token (OpenAI's top_logprobs cap).
MAX_TOP_LOGPROBS = 20
# A thinking budget's end holds 1 to this many tokens, and its start, where
# the model opens the reasoning itself, at most this many.
MAX_THINKING_END_TOKENS = 64
MAX_THINKING_START_TOKENS = 8
# The least share of the time the engine keeps the GPU at work, in percent
# (Types.hpp's kLeastGpuSharePercent): at 50 each command waits as long as it
# ran.
LEAST_GPU_SHARE_PERCENT = 50
# Patches per image, the most the vision encoder takes; the server's pixel
# cap may allow fewer.
MAX_IMAGE_PATCHES = 16384
# A frame carries at most one image's pixels (ImagePixelsFrame), which the
# patch limit bounds far below this.
MAX_FRAME_PAYLOAD_BYTES = 256 * 1024 * 1024
MAX_STATUS_JSON_BYTES = 32 * 1024 * 1024
MAX_ERROR_STRING_BYTES = 1024 * 1024
MAX_PROMPT_TOKENS = 1 << 20
MAX_LOGICAL_OUTPUT_TOKENS = 1 << 20
MAX_TOKEN_BATCH = 4096
MAX_SIMULATION_TOKENS = 32
# The parent of a mask request's first simulation token, its tree's root.
NO_PARENT = 0xFFFFFFFF
# The most words of a mask response's forced tokens: a row and a token for as
# many tokens as a request simulates, after each of its rows.
MAX_FORCED_WORDS = 2 * (MAX_SIMULATION_TOKENS + 1) * MAX_SIMULATION_TOKENS
# Images a request carries, PDF pages among them, as the engine checks them
# (ProtocolLimits::maxImageSpans): nothing is sized by the count, and the
# context bounds what the images take.
MAX_IMAGE_SPANS = 1024
MAX_MASK_WORDS = 1 << 20

_MAGIC = b"SPLH"
_HEADER = struct.Struct("<4sHHQ")
# Replay can update the integer deadlines without decoding sampling floats.
_REQUEST_HEAD = struct.Struct("<QBBQQ")
_REQUEST = struct.Struct(_REQUEST_HEAD.format + "IIIffIffffQIIIQQIIIIIBBB")
_IMAGE_SPAN = struct.Struct("<IIIIIIQQ")
# Cancel and Stop: one request id.
_REQUEST_END = struct.Struct("<Q")
# Request id, mask request id, mask words, forced token words.
_MASK_RESPONSE = struct.Struct("<QQII")
_STATUS_REQUEST = struct.Struct("<Q")
_RELEASE_REQUEST = struct.Struct("<Q")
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
_TOKENS = struct.Struct("<QIIB")
_PROMPT_LOGPROBS = struct.Struct("<QII")
_TOKEN_LOGPROB_HEAD = struct.Struct("<fB")
_TOP_LOGPROB = struct.Struct("<If")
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
assert _REQUEST.size == 125
assert _PROMPT_LOGPROBS.size == 16
assert _IMAGE_SPAN.size == 40
assert _READY.size == 21
assert _START.size == 27
assert _DONE.size == 62
assert _ERROR.size == 27
assert _STATUS_JSON.size == 8
assert _START_FAILED.size == 26
assert _WARMING.size == 8

REQUEST_FIXED_BYTES = _REQUEST.size
IMAGE_SPAN_BYTES = _IMAGE_SPAN.size


class FrameType(IntEnum):
    REQUEST = 0x0001
    CANCEL = 0x0002
    MASK_RESPONSE = 0x0003
    STATUS_REQUEST = 0x0004
    RELEASE_REQUEST = 0x0005
    STOP = 0x0006
    GPU_SHARE = 0x0007
    IMAGE_PIXELS = 0x0008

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
    PROMPT_LOGPROBS = 0x010C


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
        FrameType.PROMPT_LOGPROBS,
    }
)


class FailureClass(IntEnum):
    REQUEST_ERROR = 1
    ENGINE_UNHEALTHY = 2
    PROTOCOL_FATAL = 3


# Issue codes travel by name; the values are runtime/engine/Protocol.hpp's.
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
    # Never select the model's stop tokens, so generation runs to its output
    # limit. Only unconstrained generation can carry it.
    IGNORE_END_OF_SEQUENCE = 1 << 0
    # Report the prompt's progress while it prefills (PromptProgressEvent).
    RETURN_PROGRESS = 1 << 1
    # While the thinking is open, never select the model's stop tokens: it
    # ends only at the thinking budget's close or also_ends. Only
    # unconstrained generation with a thinking budget can carry it.
    STRICT_THINKING = 1 << 2
    # The model opens its thinking again after text (ChatFormat's
    # reasoning_returns): its thinking budget counts every block it opens
    # with the budget's start. Without it, only the block the output begins
    # in or with. Only a request whose thinking budget has a start can carry
    # it.
    THINKING_RETURNS = 1 << 3


# A request with any other bit set is a request error.
_REQUEST_FLAG_BITS = int(
    RequestFlag.IGNORE_END_OF_SEQUENCE
    | RequestFlag.RETURN_PROGRESS
    | RequestFlag.STRICT_THINKING
    | RequestFlag.THINKING_RETURNS
)


@dataclass(slots=True, frozen=True)
class SamplingParameters:
    """The defaults are greedy selection with nothing changing the logits,
    which score requests require. A top_k of 0, or one past the vocabulary,
    keeps every token; the default penalties change nothing, and a min_p of
    0 drops no token."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_p: float = 0.0


# The sampling options a request names, in the frame's order.
SAMPLING_FIELDS: tuple[str, ...] = tuple(
    field.name for field in fields(SamplingParameters)
)


@dataclass(slots=True, frozen=True)
class ImageSpan:
    """One image in the prompt: its placeholder token run, the patch grid of
    the prepared pixels, the image's own pixels at its top left before the
    padding to that grid (zero: the whole grid), and a 128-bit digest of that
    content. Placeholder token ids are identical for every image, so cache
    identity keys on spans. patch, the side of a grid patch in pixels, is the
    served tower's, which the engine knows: it is not part of the frame. A
    request carries no pixels: the engine asks for those of the images it
    encodes (PixelsRequestEvent), each sent in a frame of its own
    (ImagePixelsFrame).
    """

    offset: int
    tokens: int
    grid_height: int
    grid_width: int
    digest_lo: int
    digest_hi: int
    content_height: int = 0
    content_width: int = 0
    patch: int = 16

    @property
    def pixel_bytes(self) -> int:
        return self.grid_height * self.patch * self.grid_width * self.patch * 3


@dataclass(slots=True, frozen=True)
class ThinkingBudget:
    """A request whose thinking a budget caps may select at most `tokens`
    thinking tokens; the engine then selects the `end` tokens in order, the
    last of which closes the block. Thinking also ends where the request
    selects that close or `also_ends` first, such as a tool call's opening
    that follows thinking directly; no other end token is either. `start`,
    where not empty, is the tokens the model opens its reasoning with itself:
    the output thinks under the budget from the last of them, or from its
    start where the prompt ends with that token, and the budget ends with the
    block, as its output opens no other (RequestFlag.THINKING_RETURNS), or
    counts the thinking of every block the output opens together; once it
    has run out, the model opens no other block."""

    tokens: int
    end: tuple[int, ...]
    also_ends: int
    start: tuple[int, ...] = ()


# The request frame's thinking budget tokens without one.
_NO_THINKING_BUDGET = 0xFFFFFFFF


@dataclass(slots=True, frozen=True)
class RequestFrame:
    request_id: int
    priority: RequestPriority
    absolute_deadline_unix_micros: int
    remaining_deadline_micros: int
    logical_max_output_tokens: int
    prompt_tokens: tuple[int, ...]
    sampling: SamplingParameters
    seed: int
    constraint: ConstraintMode
    # Sorted, non-overlapping image spans, empty for text-only requests;
    # their pixels follow as the engine asks for them (ImagePixelsFrame).
    image_spans: tuple[ImageSpan, ...]
    # Option token ids for score-only requests; empty means ordinary
    # generation. Score tokens serialize after the image spans, and a
    # thinking budget's end tokens and start tokens after them.
    score_tokens: tuple[int, ...]
    # Trailing prompt tokens of the chat template's generation prompt; zero
    # when unknown. It must leave at least one prompt token.
    generation_prompt_tokens: int
    flags: RequestFlag
    # The request's cache_salt hashed to 128 bits (request_fields.cache_salt);
    # zero without one.
    cache_salt: int
    # Only a request whose thinking a budget caps has one, whether the
    # generation prompt opened it or the model opens it itself; a score
    # request never does.
    thinking_budget: ThinkingBudget | None = None
    # Where the prompt's head (its system prompt and tools) ends; zero
    # without one. It must leave at least one prompt token.
    head_tokens: int = 0
    # Output token logprobs (score requests leave both False/0).
    return_logprobs: bool = False
    top_logprobs: int = 0
    # Echo prompt token logprobs (requires return_logprobs and non-scoring).
    echo_prompt_logprobs: bool = False


@dataclass(slots=True, frozen=True)
class CancelFrame:
    request_id: int


@dataclass(slots=True, frozen=True)
class StopFrame:
    """A client stop-condition match: the engine finishes the request as
    Stop, a completion, or cancels it before its first token; a Done frame
    still ends it."""

    request_id: int


@dataclass(slots=True, frozen=True)
class MaskResponseFrame:
    request_id: int
    mask_request_id: int
    # Little-endian uint32 words, words_per_mask per mask row.
    mask_words: bytes
    # Pairs of a mask row and a token the grammar forces after the row's
    # path, the rows ascending and each row's tokens in order, at most as
    # many a row as a request simulates (Ready's mask_rows less one), which
    # keeps a response within the words the engine takes (Protocol.cpp's
    # forcedWords).
    forced_tokens: tuple[int, ...]


@dataclass(slots=True, frozen=True)
class StatusRequestFrame:
    correlation_id: int


@dataclass(slots=True, frozen=True)
class ReleaseRequestFrame:
    """Give the weights back now, as the idle release does, when the engine
    holds no request and restores none, with the idle release on or off;
    answered by a status JSON with the same correlation id."""

    correlation_id: int


@dataclass(slots=True, frozen=True)
class ImagePixelsFrame:
    """The resized uint8 RGB pixels of the image of a request's span, by its
    index in the request (ImageSpan.pixel_bytes of them), which the engine
    asked for (PixelsRequestEvent)."""

    request_id: int
    span: int
    pixels: bytes


@dataclass(slots=True, frozen=True)
class GpuShareFrame:
    """Set the share of the time the engine keeps the GPU at work, in
    percent, LEAST_GPU_SHARE_PERCENT to 100, as --gpu-share does at the
    start; answered by a status JSON with the same correlation id."""

    correlation_id: int
    percent: int


# Sent before Ready once the engine holds its weights, as its warm-up begins
# and as each step ends: on the first start after an update the warm-up also
# prepares the GPU's programs, and the 27B's start then took 118 s on a 48 GB
# M5 Pro.
@dataclass(slots=True, frozen=True)
class WarmingEvent:
    # The steps done, those memory kept from running among them, of all.
    steps_done: int
    steps: int


@dataclass(slots=True, frozen=True)
class ReadyEvent:
    max_concurrent_requests: int
    # The context this start serves: the one asked for, or what its plan
    # holds; a relaunch may serve less than the first engine did.
    max_context_tokens: int
    # Requests may carry image spans; false for a model serving without vision.
    vision: bool
    # The target's logit rows a token mask covers; the rows of one mask
    # request, before the anchor and after each of a verify block's rows; and
    # the tokens that end generation.
    vocabulary_size: int
    mask_rows: int
    stop_token_ids: tuple[int, ...]


# Where the state a request resumes from was: none for a cold start, a RAM
# copy, or the SSD cache's copy alone; the values are runtime/engine/
# Types.hpp's.
class StateSource(IntEnum):
    NONE = 0
    MEMORY = 1
    DISK = 2


class ReuseEnd(IntEnum):
    """Why a start's reuse stopped (engine::ReuseEnd): nothing matched; the
    prompt parts from the cache where the matched KV ends; KV matched past the
    state it resumed from; or a read from the SSD cache failed."""

    NOTHING_MATCHED = 0
    PREFIX_END = 1
    KV_WITHOUT_STATE = 2
    DISK_READ_FAILED = 3


@dataclass(slots=True, frozen=True)
class StartEvent:
    request_id: int
    lane: int
    # What the request found in the cache: the tokens of the state it resumes
    # from, zero for a cold start; the prompt's tokens whose KV the cache
    # matched, the state's included; where that state was; and whether a
    # matched block past the state once held a state that is gone from both
    # tiers; why its reuse stopped, and that end's tokens (engine::StartFound).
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
class TopLogprob:
    token: int
    logprob: float


@dataclass(slots=True, frozen=True)
class TokenLogprob:
    logprob: float
    top: tuple[TopLogprob, ...] = ()


@dataclass(slots=True, frozen=True)
class TokensEvent:
    request_id: int
    sequence_offset: int
    tokens: tuple[int, ...]
    logprobs: tuple[TokenLogprob, ...] = ()


@dataclass(slots=True, frozen=True)
class PromptLogprobsEvent:
    request_id: int
    start_position: int
    logprobs: tuple[TokenLogprob, ...] = ()


@dataclass(slots=True, frozen=True)
class MaskRequestEvent:
    request_id: int
    mask_request_id: int
    words_per_mask: int
    simulation_tokens: tuple[int, ...]
    # Each token's parent, the index of the token before it on its path;
    # the first token's is NO_PARENT. A parent comes before its child.
    parents: tuple[int, ...]

    @property
    def mask_rows(self) -> int:
        """Rows before the first simulated token and after each token's path.

        The initial request carries no tokens and therefore has one row. A
        verify request carries its verify block's tree: its rows' tokens in
        preorder, the pending anchor first, each with its parent row; its
        target-logit rows consume masks beginning at row one, a row's mask
        the one after its own path.
        """
        return len(self.simulation_tokens) + 1


@dataclass(slots=True, frozen=True)
class PixelsRequestEvent:
    """The engine asks for the pixels of the images of a request's spans, by
    their index in the request, ascending: those its start or resume encodes,
    past the prefix it restores, which it does not hold. It starts once each
    is there (ImagePixelsFrame)."""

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
    # Raw final-position logits for a score-only request, in requested token
    # order; empty for generation and for cancelled or failed scoring.
    option_logits: tuple[float, ...]
    # Tokens whose KV the request read from cached blocks another request
    # computed, past its cached prefix.
    deduplicated_tokens: int = 0
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    draft_cycles: int = 0
    # A LENGTH end short of the request's logical maximum, at a bound of the
    # engine's own: the SSD cache's quota, or memory a lone lane could not
    # grow past. It ends the response as its context would.
    bounded: bool = False


class CapacityLimit(IntEnum):
    """What a request that cannot fit even alone lacked (engine::
    CapacityLimit): memory, memory beside its images, an SSD cache that takes
    no writes, or the SSD cache's quota of active KV; none for any other
    failure."""

    NONE = 0
    MEMORY = 1
    IMAGE_MEMORY = 2
    CLOSED_DISK = 3
    DISK_QUOTA = 4


@dataclass(slots=True, frozen=True)
class ErrorEvent:
    failure_class: FailureClass
    request_id: int
    retryable: bool
    code: bytes
    message: bytes
    # For a retryable request error, the seconds after which a retry may
    # succeed, as when the SSD cache's write budget refills; 0 for at once.
    retry_after_seconds: int = 0
    # For a request that cannot fit even alone, what it lacked and the most
    # prompt tokens that holds it now, 0 where the engine cannot say.
    capacity_limit: CapacityLimit = CapacityLimit.NONE
    fits_tokens: int = 0


# The JSON is opaque to the transport: the document carries its own
# schema_version.
@dataclass(slots=True, frozen=True)
class StatusJsonEvent:
    correlation_id: int
    json: bytes


# Why a start failed, for the restart decision and the app's words; the values
# are runtime/engine/Protocol.hpp's.
class StartFailureKind(IntEnum):
    INTERNAL = 0
    HOST_MEMORY = 1
    DRIVER_ALLOCATION = 2
    MEMORY_BUDGET = 3
    CONTEXT_BUDGET = 4
    CONFIGURATION = 5
    MODEL = 6
    DEVICE = 7
    # A start command failed for want of GPU memory: another process holds
    # what the model's commands need; a retry would take it from that process.
    COMMAND_MEMORY = 8


# What bounds a shortfall: the Metal budget the Mac gives, the one
# --max-memory set, or the SSD cache's room for spilled KV.
class ShortfallBound(IntEnum):
    DEVICE_MEMORY = 0
    MAX_MEMORY = 1
    DISK = 2


# Sent in place of Ready by a start that fails. The shortfall is all zero but
# for MEMORY_BUDGET, which sets the bytes, and CONTEXT_BUDGET, the context
# its plan holds.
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
    | PromptLogprobsEvent
)


# The supervision budgets the server and the engine time each other by, in
# milliseconds (runtime/Supervision.hpp; protocol_golden.txt "supervision"
# pins them).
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
    """A client frame's failure fails the request it names. One that names
    none cannot be answered as a request's error and fails the stream, as
    the engine classifies it (Protocol.cpp requestIssue)."""
    _fail(
        FailureClass.REQUEST_ERROR if request_id else FailureClass.PROTOCOL_FATAL,
        code,
        message,
        request_id,
    )


def _allocation_issue(message: str) -> ProtocolIssue:
    return _issue(FailureClass.ENGINE_UNHEALTHY, IssueCode.ALLOCATION_FAILURE, message)


def _integer(value: object, minimum: int, maximum: int, label: str) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be an integer in [{minimum}, {maximum}]")
    return value


def _u32(value: object, label: str) -> int:
    return _integer(value, 0, 0xFFFFFFFF, label)


def _u64(value: object, label: str) -> int:
    return _integer(value, 0, 0xFFFFFFFFFFFFFFFF, label)


def _float32(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a float32 value")
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError(f"{label} must be a float32 value") from error


def _sampling_values(sampling: SamplingParameters) -> tuple:
    """The sampling block as the frame carries it, in its wire order."""
    return (
        _float32(sampling.temperature, "temperature"),
        _float32(sampling.top_p, "top_p"),
        _u32(sampling.top_k, "top_k"),
        _float32(sampling.presence_penalty, "presence_penalty"),
        _float32(sampling.frequency_penalty, "frequency_penalty"),
        _float32(sampling.repetition_penalty, "repetition_penalty"),
        _float32(sampling.min_p, "min_p"),
    )


_NEUTRAL_SAMPLING = _sampling_values(SamplingParameters())
# A sampling temperature is 0 or a normal float32: the kernels divide by it,
# and Metal flushes a subnormal one to zero.
_FLOAT32_MIN = float.fromhex("0x1p-126")


def _enum_value(value: object, enum_type: type[IntEnum], label: str) -> IntEnum:
    if isinstance(value, bool):
        raise ValueError(f"{label} is not defined by native protocol")
    try:
        return enum_type(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} is not defined by native protocol") from error


def _bytes(value: object, label: str) -> bytes:
    if type(value) is not bytes:
        raise ValueError(f"{label} must be bytes")
    return value


def _words(values: object, label: str) -> array.array:
    """A tuple of uint32 words as an array, laid out as the frame carries them."""
    if type(values) is not tuple:
        raise ValueError(f"{label} must be a tuple of uint32 values")
    # Prompts run to a million words, so accept the common valid case in C:
    # the array refuses an int outside uint32. Anything else falls through to
    # the per-word check for its exact error.
    if set(map(type, values)) == {int}:
        try:
            return array.array("I", values)
        except OverflowError:
            pass
    return array.array("I", (_u32(value, f"{label} element") for value in values))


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
        case FrameType.STATUS_REQUEST:
            bounds = (_STATUS_REQUEST.size, _STATUS_REQUEST.size)
        case FrameType.RELEASE_REQUEST:
            bounds = (_RELEASE_REQUEST.size, _RELEASE_REQUEST.size)
        case FrameType.GPU_SHARE:
            bounds = (_GPU_SHARE.size, _GPU_SHARE.size)
        case FrameType.IMAGE_PIXELS:
            # An image of the most patches, the engine checks, of the tower's
            # side, which the frame does not name.
            bounds = (_IMAGE_PIXELS.size + 1, MAX_FRAME_PAYLOAD_BYTES)
        case FrameType.READY:
            # The stop tokens are the target's, inside its vocabulary; the
            # frame limit is the bound.
            bounds = (_READY.size, MAX_FRAME_PAYLOAD_BYTES)
        case FrameType.PROMPT_PROGRESS:
            bounds = (_PROMPT_PROGRESS.size, _PROMPT_PROGRESS.size)
        case FrameType.START:
            bounds = (_START.size, _START.size)
        case FrameType.TOKENS:
            bounds = (
                _TOKENS.size,
                _TOKENS.size
                + MAX_TOKEN_BATCH
                * (4 + _TOKEN_LOGPROB_HEAD.size + MAX_TOP_LOGPROBS * _TOP_LOGPROB.size),
            )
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
        case FrameType.PROMPT_LOGPROBS:
            bounds = (
                _PROMPT_LOGPROBS.size,
                _PROMPT_LOGPROBS.size
                + MAX_PROMPT_TOKENS
                * (_TOKEN_LOGPROB_HEAD.size + MAX_TOP_LOGPROBS * _TOP_LOGPROB.size),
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


def _image_spans_check(request: RequestFrame, prompt_tokens: int) -> None:
    previous_end = 0
    for span in request.image_spans:
        offset = _u32(span.offset, "image span offset")
        tokens = _u32(span.tokens, "image span tokens")
        grid_height = _u32(span.grid_height, "image grid height")
        grid_width = _u32(span.grid_width, "image grid width")
        _u64(span.digest_lo, "image digest")
        _u64(span.digest_hi, "image digest")
        content_height = _u32(span.content_height, "image content height")
        content_width = _u32(span.content_width, "image content width")
        if (
            grid_height < 2
            or grid_width < 2
            or grid_height % 2
            or grid_width % 2
            or grid_height * grid_width > MAX_IMAGE_PATCHES
        ):
            raise ValueError("image grid must be even-sided and within the patch limit")
        if tokens != (grid_height // 2) * (grid_width // 2):
            raise ValueError("image span tokens must equal the merged grid size")
        if (
            content_height > grid_height * span.patch
            or content_width > grid_width * span.patch
        ):
            raise ValueError("image content must lie inside its grid")
        if offset < previous_end or offset + tokens > prompt_tokens:
            raise ValueError(
                "image spans must be sorted, non-overlapping runs inside the prompt"
            )
        previous_end = offset + tokens


def _validated_request(
    request: RequestFrame,
) -> tuple[array.array, array.array, tuple, array.array]:
    """The request's prompt and score words as uint32 arrays, its float32
    sampling block and its thinking end words, each checked once; raises a
    ProtocolError with the first rule the request breaks."""
    try:
        request_id = _u64(request.request_id, "request id")
        if not request_id:
            raise ValueError("request id must be non-zero")
    except ValueError as error:
        _fail_request(IssueCode.INVALID_REQUEST_ID, str(error))
    try:
        _enum_value(request.priority, RequestPriority, "request priority")
        constraint = _enum_value(request.constraint, ConstraintMode, "constraint mode")
        flags = _u32(
            int(request.flags)
            if isinstance(request.flags, RequestFlag)
            else request.flags,
            "request flags",
        )
        if flags & ~_REQUEST_FLAG_BITS:
            raise ValueError("request flags are not defined by native protocol")
    except ValueError as error:
        _fail_request(IssueCode.INVALID_ENUM_VALUE, str(error), request_id)
    try:
        absolute = _u64(request.absolute_deadline_unix_micros, "absolute deadline")
        remaining = _u64(request.remaining_deadline_micros, "remaining deadline")
        if not absolute or not remaining:
            raise ValueError("absolute and remaining deadlines must be non-zero")
    except ValueError as error:
        _fail_request(IssueCode.INVALID_DEADLINE, str(error), request_id)
    try:
        output_tokens = _u32(request.logical_max_output_tokens, "logical max output")
        prompt = _words(request.prompt_tokens, "prompt tokens")
        scores = _words(request.score_tokens, "score tokens")
        if scores:
            if output_tokens:
                _fail_request(
                    IssueCode.INVALID_COUNT,
                    "score requests must not generate output tokens",
                    request_id,
                )
        elif not output_tokens or output_tokens > MAX_LOGICAL_OUTPUT_TOKENS:
            raise ValueError("logical max output token count exceeds its limit")
        if not prompt or len(prompt) > MAX_PROMPT_TOKENS:
            raise ValueError("prompt token count exceeds its limit")
        if len(request.image_spans) > MAX_IMAGE_SPANS:
            raise ValueError("image span count exceeds its limit")
    except ValueError as error:
        _fail_request(IssueCode.LIMIT_EXCEEDED, str(error), request_id)
    try:
        _image_spans_check(request, len(prompt))
        generation = _u32(request.generation_prompt_tokens, "generation prompt tokens")
        if generation >= len(prompt):
            raise ValueError("generation prompt must leave a prompt token")
        if _u32(request.head_tokens, "head tokens") >= len(prompt):
            raise ValueError("head must leave a prompt token")
        if scores and request.image_spans:
            raise ValueError("score requests are text-only")
        if scores and (
            len(scores) < MIN_SCORE_TOKENS
            or len(scores) > MAX_SCORE_TOKENS
            or len(set(scores)) != len(scores)
        ):
            raise ValueError(
                f"score requests need {MIN_SCORE_TOKENS}..{MAX_SCORE_TOKENS} "
                "distinct option tokens"
            )
    except ValueError as error:
        _fail_request(IssueCode.INVALID_COUNT, str(error), request_id)
    try:
        sampling = _sampling_values(request.sampling)
        temperature, top_p, _, presence, frequency, repetition, min_p = sampling
        if (
            not (temperature == 0.0 or _FLOAT32_MIN <= temperature < math.inf)
            or not math.isfinite(top_p)
            or not 0.0 < top_p <= 1.0
            or not 0.0 <= min_p <= 1.0
        ):
            raise ValueError(
                "sampling requires temperature 0 or at least FLT_MIN, top_p in "
                "(0,1] and min_p in [0,1]"
            )
        if (
            not abs(presence) <= 2.0
            or not abs(frequency) <= 2.0
            or not math.isfinite(repetition)
            or repetition <= 0.0
        ):
            raise ValueError(
                "sampling requires presence and frequency penalties in "
                "[-2,2] and a positive repetition penalty"
            )
        if scores and sampling != _NEUTRAL_SAMPLING:
            raise ValueError("score requests require default greedy sampling")
    except (AttributeError, ValueError) as error:
        _fail_request(IssueCode.INVALID_SAMPLING, str(error), request_id)
    thinking = request.thinking_budget
    end = array.array("I")
    start = array.array("I")
    if thinking is not None:
        try:
            if scores:
                raise ValueError("score requests take no thinking budget")
            _integer(thinking.tokens, 0, _NO_THINKING_BUDGET - 1, "thinking budget")
            end = _words(thinking.end, "thinking end tokens")
            start = _words(thinking.start, "thinking start tokens")
            also_ends = _u32(thinking.also_ends, "thinking end token")
            if not 1 <= len(end) <= MAX_THINKING_END_TOKENS:
                raise ValueError(
                    f"thinking end token count must be in [1, {MAX_THINKING_END_TOKENS}]"
                )
            if len(start) > MAX_THINKING_START_TOKENS:
                raise ValueError(
                    "thinking start token count must be at most "
                    f"{MAX_THINKING_START_TOKENS}"
                )
            # Thinking ends where its end does, and nowhere inside it.
            if end[-1] in end[:-1] or also_ends in end[:-1]:
                raise ValueError("only the last thinking end token may end thinking")
        except (AttributeError, ValueError) as error:
            _fail_request(IssueCode.INVALID_COUNT, str(error), request_id)
    if scores and constraint is not ConstraintMode.NONE:
        _fail_request(
            IssueCode.INVALID_CONSTRAINT,
            "score requests do not accept output constraints",
            request_id,
        )
    # A grammar decides where constrained output ends.
    if flags & RequestFlag.IGNORE_END_OF_SEQUENCE and (
        scores or constraint is not ConstraintMode.NONE
    ):
        _fail_request(
            IssueCode.INVALID_CONSTRAINT,
            "only unconstrained generation can ignore end-of-sequence",
            request_id,
        )
    # Strict thinking ends where the thinking budget's end does.
    if flags & RequestFlag.STRICT_THINKING and (
        scores or constraint is not ConstraintMode.NONE or thinking is None
    ):
        _fail_request(
            IssueCode.INVALID_CONSTRAINT,
            "only unconstrained generation with a thinking budget can think strictly",
            request_id,
        )
    # Thinking opens again where the budget's start does.
    if flags & RequestFlag.THINKING_RETURNS and not start:
        _fail_request(
            IssueCode.INVALID_COUNT,
            "only a thinking budget with a start can open thinking again",
            request_id,
        )
    try:
        _u64(request.seed, "seed")
        _integer(request.cache_salt, 0, (1 << 128) - 1, "cache salt")
    except ValueError as error:
        _fail_request(IssueCode.INTEGER_OVERFLOW, str(error), request_id)
    if not isinstance(request.return_logprobs, bool):
        _fail_request(
            IssueCode.INVALID_ENUM_VALUE,
            "return_logprobs must be a boolean",
            request_id,
        )
    try:
        top_logprobs = _integer(
            request.top_logprobs, 0, MAX_TOP_LOGPROBS, "top_logprobs"
        )
    except ValueError as error:
        _fail_request(IssueCode.LIMIT_EXCEEDED, str(error), request_id)
    if not request.return_logprobs and top_logprobs:
        _fail_request(
            IssueCode.INVALID_COUNT,
            "top_logprobs requires return_logprobs",
            request_id,
        )
    if scores and request.return_logprobs:
        _fail_request(
            IssueCode.INVALID_COUNT,
            "score requests cannot return logprobs",
            request_id,
        )
    if not isinstance(request.echo_prompt_logprobs, bool):
        _fail_request(
            IssueCode.INVALID_ENUM_VALUE,
            "echo_prompt_logprobs must be a boolean",
            request_id,
        )
    if request.echo_prompt_logprobs and not request.return_logprobs:
        _fail_request(
            IssueCode.INVALID_COUNT,
            "echo_prompt_logprobs requires return_logprobs",
            request_id,
        )
    return prompt, scores, sampling, end, start


def _mask_payload(values):
    if not isinstance(values, bytes):
        raise ValueError("mask words must be bytes")
    if len(values) % 4:
        raise ValueError("mask bytes must contain complete uint32 words")
    return values


def _frame(frame_type: FrameType, payload_bytes: int) -> bytearray:
    """A frame's header, in a buffer sized for the payload written after it."""
    frame = bytearray(FRAME_HEADER_BYTES + payload_bytes)
    _HEADER.pack_into(
        frame, 0, _MAGIC, PROTOCOL_VERSION, int(frame_type), payload_bytes
    )
    return frame


def _request_frame(request: RequestFrame) -> bytearray:
    """The whole request frame, header included, in one buffer that each part
    is copied into once: a prompt runs to a million tokens."""
    prompt, scores, sampling, end, start = _validated_request(request)
    prompt_offset = FRAME_HEADER_BYTES + _REQUEST.size
    spans_offset = prompt_offset + 4 * len(prompt)
    scores_offset = spans_offset + _IMAGE_SPAN.size * len(request.image_spans)
    end_offset = scores_offset + 4 * len(scores)
    start_offset = end_offset + 4 * len(end)
    payload_bytes = start_offset + 4 * len(start) - FRAME_HEADER_BYTES
    if issue := _payload_length_issue(FrameType.REQUEST, payload_bytes):
        _fail_request(issue.code, issue.message, request.request_id)
    frame = _frame(FrameType.REQUEST, payload_bytes)
    _REQUEST.pack_into(
        frame,
        FRAME_HEADER_BYTES,
        request.request_id,
        int(request.priority),
        int(request.constraint),
        request.absolute_deadline_unix_micros,
        request.remaining_deadline_micros,
        request.logical_max_output_tokens,
        len(request.prompt_tokens),
        len(request.image_spans),
        *sampling,
        request.seed,
        len(request.score_tokens),
        request.generation_prompt_tokens,
        request.flags,
        request.cache_salt & 0xFFFFFFFFFFFFFFFF,
        request.cache_salt >> 64,
        *(
            (_NO_THINKING_BUDGET, 0, 0)
            if request.thinking_budget is None
            else (
                request.thinking_budget.tokens,
                len(end),
                request.thinking_budget.also_ends,
            )
        ),
        request.head_tokens,
        len(start),
        1 if request.return_logprobs else 0,
        request.top_logprobs,
        1 if request.echo_prompt_logprobs else 0,
    )
    for index, span in enumerate(request.image_spans):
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
        view[start_offset:] = memoryview(start).cast("B")
    return frame


def _request_end_frame(frame_type: FrameType, request_id: object) -> bytearray:
    """A Cancel or Stop frame: one non-zero request id."""
    name = frame_type.name.lower()
    try:
        if not _u64(request_id, f"{name} request id"):
            raise ValueError(f"{name} request id must be non-zero")
    except ValueError as error:
        _fail_request(IssueCode.INVALID_REQUEST_ID, str(error))
    frame = _frame(frame_type, _REQUEST_END.size)
    _REQUEST_END.pack_into(frame, FRAME_HEADER_BYTES, request_id)
    return frame


def _mask_response_frame(response: MaskResponseFrame) -> bytearray:
    request_id = 0
    try:
        request_id = _u64(response.request_id, "mask response request id")
        mask_request_id = _u64(response.mask_request_id, "mask request id")
        if not request_id or not mask_request_id:
            raise ValueError("mask response request ids must be non-zero")
    except ValueError as error:
        _fail_request(IssueCode.INVALID_REQUEST_ID, str(error), request_id)
    try:
        mask = _mask_payload(response.mask_words)
        forced = _words(response.forced_tokens, "forced tokens").tobytes()
        if not mask or len(mask) // 4 > MAX_MASK_WORDS:
            raise ValueError("mask response word count exceeds its limit")
        if len(forced) // 4 > MAX_FORCED_WORDS or len(forced) % 8:
            raise ValueError(
                "mask response forced tokens are not pairs within their limit"
            )
    except ValueError as error:
        _fail_request(IssueCode.LIMIT_EXCEEDED, str(error), request_id)
    frame = _frame(
        FrameType.MASK_RESPONSE, _MASK_RESPONSE.size + len(mask) + len(forced)
    )
    _MASK_RESPONSE.pack_into(
        frame,
        FRAME_HEADER_BYTES,
        request_id,
        mask_request_id,
        len(mask) // 4,
        len(forced) // 4,
    )
    start = FRAME_HEADER_BYTES + _MASK_RESPONSE.size
    frame[start : start + len(mask)] = mask
    frame[start + len(mask) :] = forced
    return frame


def _status_request_frame(request: StatusRequestFrame) -> bytearray:
    try:
        correlation_id = _u64(request.correlation_id, "status correlation id")
    except ValueError as error:
        _fail_request(IssueCode.INTEGER_OVERFLOW, str(error))
    frame = _frame(FrameType.STATUS_REQUEST, _STATUS_REQUEST.size)
    _STATUS_REQUEST.pack_into(frame, FRAME_HEADER_BYTES, correlation_id)
    return frame


def _release_request_frame(request: ReleaseRequestFrame) -> bytearray:
    try:
        correlation_id = _u64(request.correlation_id, "release correlation id")
    except ValueError as error:
        _fail_request(IssueCode.INTEGER_OVERFLOW, str(error))
    frame = _frame(FrameType.RELEASE_REQUEST, _RELEASE_REQUEST.size)
    _RELEASE_REQUEST.pack_into(frame, FRAME_HEADER_BYTES, correlation_id)
    return frame


def _image_pixels_frame(pixels: ImagePixelsFrame) -> bytearray:
    """An image's pixels, copied once into the frame's buffer."""
    request_id = 0
    try:
        request_id = _u64(pixels.request_id, "image pixels request id")
        if not request_id:
            raise ValueError("image pixels request id must be non-zero")
        span = _u32(pixels.span, "image pixels span")
    except ValueError as error:
        _fail_request(IssueCode.INVALID_REQUEST_ID, str(error), request_id)
    payload_bytes = _IMAGE_PIXELS.size + len(_bytes(pixels.pixels, "image pixels"))
    if issue := _payload_length_issue(FrameType.IMAGE_PIXELS, payload_bytes):
        _fail_request(issue.code, issue.message, request_id)
    frame = _frame(FrameType.IMAGE_PIXELS, payload_bytes)
    _IMAGE_PIXELS.pack_into(frame, FRAME_HEADER_BYTES, request_id, span)
    with memoryview(frame) as view:
        view[FRAME_HEADER_BYTES + _IMAGE_PIXELS.size :] = pixels.pixels
    return frame


def _gpu_share_frame(share: GpuShareFrame) -> bytearray:
    try:
        correlation_id = _u64(share.correlation_id, "GPU share correlation id")
    except ValueError as error:
        _fail_request(IssueCode.INTEGER_OVERFLOW, str(error))
    if (
        not isinstance(share.percent, int)
        or isinstance(share.percent, bool)
        or not LEAST_GPU_SHARE_PERCENT <= share.percent <= 100
    ):
        _fail_request(
            IssueCode.LIMIT_EXCEEDED,
            f"GPU share must be from {LEAST_GPU_SHARE_PERCENT} to 100 percent",
        )
    frame = _frame(FrameType.GPU_SHARE, _GPU_SHARE.size)
    _GPU_SHARE.pack_into(frame, FRAME_HEADER_BYTES, correlation_id, share.percent)
    return frame


# What a request's fingerprint leaves out: what differs between a request and
# its retry (its id, priority, deadlines and seed, random per request unless
# the client sets it).
_UNFINGERPRINTED = frozenset(
    {
        "request_id",
        "priority",
        "absolute_deadline_unix_micros",
        "remaining_deadline_micros",
        "seed",
    }
)
_TOKEN_FIELDS = frozenset({"prompt_tokens", "score_tokens"})


def request_fingerprint(request: RequestFrame) -> bytes:
    """The SHA-256 of what a request asks the engine, which its retries share:
    every field but those _UNFINGERPRINTED names."""
    digest = hashlib.sha256()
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
    """Validate and serialize one client message as a whole frame, built in
    one buffer: an image's pixels are copied once."""
    try:
        if isinstance(message, RequestFrame):
            return _request_frame(message)
        if isinstance(message, CancelFrame):
            return _request_end_frame(FrameType.CANCEL, message.request_id)
        if isinstance(message, MaskResponseFrame):
            return _mask_response_frame(message)
        if isinstance(message, StatusRequestFrame):
            return _status_request_frame(message)
        if isinstance(message, ReleaseRequestFrame):
            return _release_request_frame(message)
        if isinstance(message, StopFrame):
            return _request_end_frame(FrameType.STOP, message.request_id)
        if isinstance(message, GpuShareFrame):
            return _gpu_share_frame(message)
        if isinstance(message, ImagePixelsFrame):
            return _image_pixels_frame(message)
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while serializing a client frame")
        ) from error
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
    try:
        payload = _bytes(frame.payload, "frame payload")
    except ValueError as error:
        _fatal(IssueCode.INVALID_PAYLOAD_LENGTH, str(error))
    if issue := _payload_length_issue(frame_type, len(payload)):
        raise ProtocolError(issue)
    return frame_type, payload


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
    """Re-stamp a REQUEST frame's absolute deadline as ``now`` plus its budget.

    Every other byte, and every other frame type, is left as it is. Only the
    integer head is unpacked: decoding and repacking a signaling NaN would
    change its bits. Invalid and incomplete frames may be the reason for the
    trace, so no validator runs and short fixed prefixes pass through.
    """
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
        stops = _tail(payload, _READY.size, stop_count, "I", "stop token", 0)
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
        return ReadyEvent(concurrent, context, bool(vision), vocabulary, rows, stops)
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
        request_id, offset, count, has_logprobs = _TOKENS.unpack_from(payload)
        if not request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID, "tokens event request id must be non-zero"
            )
        if has_logprobs > 1:
            _fatal(
                IssueCode.INVALID_ENUM_VALUE,
                "tokens event has_logprobs must be 0 or 1",
                request_id,
            )
        if not count or count > MAX_TOKEN_BATCH:
            _fatal(
                IssueCode.LIMIT_EXCEEDED,
                "tokens event batch size is invalid",
                request_id,
            )
        tokens_end = _TOKENS.size + count * 4
        if len(payload) < tokens_end:
            _fatal(
                IssueCode.INVALID_PAYLOAD_LENGTH,
                "tokens event token payload is truncated",
                request_id,
            )
        token_values = array.array("I")
        token_values.frombytes(payload[_TOKENS.size : tokens_end])
        tokens = tuple(token_values)
        if offset + len(tokens) > 0xFFFFFFFF:
            _fatal(
                IssueCode.INTEGER_OVERFLOW,
                "tokens event sequence range overflows uint32",
                request_id,
            )
        if not has_logprobs:
            if len(payload) != tokens_end:
                _fatal(
                    IssueCode.INVALID_PAYLOAD_LENGTH,
                    "tokens event carries trailing bytes",
                    request_id,
                )
            return TokensEvent(request_id, offset, tokens)
        pos = tokens_end
        logprobs = []
        for _ in range(count):
            if pos + _TOKEN_LOGPROB_HEAD.size > len(payload):
                _fatal(
                    IssueCode.INVALID_PAYLOAD_LENGTH,
                    "tokens event logprob entry is truncated",
                    request_id,
                )
            lp, top_count = _TOKEN_LOGPROB_HEAD.unpack_from(payload, pos)
            pos += _TOKEN_LOGPROB_HEAD.size
            if not math.isfinite(lp):
                _fatal(
                    IssueCode.INVALID_COUNT,
                    "tokens event logprob must be finite",
                    request_id,
                )
            if top_count > MAX_TOP_LOGPROBS:
                _fatal(
                    IssueCode.LIMIT_EXCEEDED,
                    "tokens event top_logprobs exceeds its limit",
                    request_id,
                )
            alts_end = pos + top_count * _TOP_LOGPROB.size
            if alts_end > len(payload):
                _fatal(
                    IssueCode.INVALID_PAYLOAD_LENGTH,
                    "tokens event top_logprobs entries are truncated",
                    request_id,
                )
            alts = []
            for _ in range(top_count):
                alt_token, alt_lp = _TOP_LOGPROB.unpack_from(payload, pos)
                pos += _TOP_LOGPROB.size
                if not math.isfinite(alt_lp):
                    _fatal(
                        IssueCode.INVALID_COUNT,
                        "tokens event top logprob must be finite",
                        request_id,
                    )
                alts.append(TopLogprob(alt_token, alt_lp))
            logprobs.append(TokenLogprob(lp, tuple(alts)))
        if pos != len(payload):
            _fatal(
                IssueCode.INVALID_PAYLOAD_LENGTH,
                "tokens event carries trailing bytes",
                request_id,
            )
        return TokensEvent(request_id, offset, tokens, tuple(logprobs))
    if frame_type is FrameType.PROMPT_LOGPROBS:
        request_id, start_position, count = _PROMPT_LOGPROBS.unpack_from(payload)
        if not request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID,
                "prompt logprobs event request id must be non-zero",
            )
        if start_position == 0 or count == 0 or count > MAX_PROMPT_TOKENS:
            _fatal(
                IssueCode.INVALID_COUNT,
                "prompt logprobs event range is invalid",
                request_id,
            )
        if start_position + count > MAX_PROMPT_TOKENS:
            _fatal(
                IssueCode.LIMIT_EXCEEDED,
                "prompt logprobs event exceeds prompt limit",
                request_id,
            )
        pos = _PROMPT_LOGPROBS.size
        logprobs = []
        for _ in range(count):
            if pos + _TOKEN_LOGPROB_HEAD.size > len(payload):
                _fatal(
                    IssueCode.INVALID_PAYLOAD_LENGTH,
                    "prompt logprobs event entry is truncated",
                    request_id,
                )
            lp, top_count = _TOKEN_LOGPROB_HEAD.unpack_from(payload, pos)
            pos += _TOKEN_LOGPROB_HEAD.size
            if not math.isfinite(lp):
                _fatal(
                    IssueCode.INVALID_COUNT,
                    "prompt logprobs event logprob must be finite",
                    request_id,
                )
            if top_count > MAX_TOP_LOGPROBS:
                _fatal(
                    IssueCode.LIMIT_EXCEEDED,
                    "prompt logprobs event top_logprobs exceeds its limit",
                    request_id,
                )
            alts_end = pos + top_count * _TOP_LOGPROB.size
            if alts_end > len(payload):
                _fatal(
                    IssueCode.INVALID_PAYLOAD_LENGTH,
                    "prompt logprobs event top_logprobs entries are truncated",
                    request_id,
                )
            alts = []
            for _ in range(top_count):
                alt_token, alt_lp = _TOP_LOGPROB.unpack_from(payload, pos)
                pos += _TOP_LOGPROB.size
                if not math.isfinite(alt_lp):
                    _fatal(
                        IssueCode.INVALID_COUNT,
                        "prompt logprobs event top logprob must be finite",
                        request_id,
                    )
                alts.append(TopLogprob(alt_token, alt_lp))
            logprobs.append(TokenLogprob(lp, tuple(alts)))
        if pos != len(payload):
            _fatal(
                IssueCode.INVALID_PAYLOAD_LENGTH,
                "prompt logprobs event carries trailing bytes",
                request_id,
            )
        return PromptLogprobsEvent(request_id, start_position, tuple(logprobs))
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
        # The first token is the tree's root, and every other follows one
        # before it.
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
    """Decode and strictly validate one engine event."""

    try:
        return _decode_event(frame)
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while decoding protocol message")
        ) from error


class FrameParser:
    """Incremental, one-frame-at-a-time parser of engine events. A client
    frame type is an unknown frame type."""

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
        try:
            view = memoryview(data).cast("B")
        except (TypeError, ValueError) as error:
            return self._fail(
                0,
                _issue(
                    FailureClass.PROTOCOL_FATAL,
                    IssueCode.INVALID_PAYLOAD_LENGTH,
                    f"parser input must be a contiguous byte buffer: {error}",
                ),
            )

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
