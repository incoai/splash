"""Native request submission, cancellation, recovery and completion ownership."""

import collections
import copy
import functools
import math
import queue
import threading
import time
from array import array
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from tokenizers.decoders import DecodeStream

from . import json_codec, supervision
from . import protocol as wire
from . import runtime as engine_runtime
from .chat_format import THINK_END, ChatFormat
from .constraints import TokenConstraint
from .diagnostics import print_status
from .errors import APIError, CapacityError, ConstraintError, ContextLengthError
from .latency import RequestLatency
from .metrics import metrics_dict
from .output import StopSearch, TagMarker, read_call
from .tool_schema import MAX_NAME_LENGTH, ToolPolicy, offers_calls

# Engine outcomes whose message the engine words from its own limits and
# counts, never from a request: the console prints it beside the code, and
# the client gets it as it is, or for a request that cannot fit even alone
# as a prompt over the context (CapacityError).
_ENGINE_RESOURCE_CODES = frozenset(
    {"capacity_exhausted", "kv_disk_quota", "kv_write_budget", "resource_timeout"}
)


class ThinkingEndError(ValueError):
    """A thinking end, --thinking-end-text or the chat template's close, the
    model's tokenizer cannot end thinking with."""


def thinking_end_tokens(tokenizer, text, chat_format):
    """The tokens the engine selects where a thinking budget runs out: those
    of the text, --thinking-end-text or else the close the chat template
    writes after a reasoning (ChatTemplate.thinking_end), which must encode
    as text then chat_format's close of thinking as its own token, at most
    wire.MAX_THINKING_END_TOKENS tokens. The text ends with </think>, which
    stands for the close of a model that closes its thinking otherwise
    (Inkling 2's <|end_message|>), so that one text ends every family's
    thinking, as the app passes it to every model; it holds none of the
    tokenizer's added tokens, the template's special tokens. None without a
    text, where the close alone ends thinking (NativeBackend)."""
    if text is None:
        return None
    written = text
    if text.endswith(THINK_END):
        written = text.removesuffix(THINK_END) + chat_format.think_close
    tokens = tuple(tokenizer.encode(written, add_special_tokens=False))
    if (
        not tokens
        or tokens[-1] != chat_format.think_end_id
        or not tokenizer.added_tokens_decoder.keys().isdisjoint(tokens[:-1])
    ):
        raise ThinkingEndError(
            f"the thinking end {text!r} must end with {THINK_END} and hold no "
            "other special token"
        )
    if len(tokens) > wire.MAX_THINKING_END_TOKENS:
        raise ThinkingEndError(
            f"the thinking end {text!r} takes {len(tokens)} tokens; the most is "
            f"{wire.MAX_THINKING_END_TOKENS}"
        )
    return tokens


def _begun(tokens, opening):
    """How many of `opening`'s first tokens, fewer than all of them,
    `tokens` end with, the most that do."""
    return max(
        (
            length
            for length in range(len(opening))
            if tuple(tokens[len(tokens) - length :]) == tuple(opening[:length])
        ),
        default=0,
    )


# A start's state source as usage names it: null for none.
_STATE_SOURCES = {
    wire.StateSource.NONE: None,
    wire.StateSource.MEMORY: "memory",
    wire.StateSource.DISK: "disk",
}
# Why a start's reuse stopped (wire.ReuseEnd), as usage, the log and /status
# name it.
REUSE_ENDS = {
    wire.ReuseEnd.NOTHING_MATCHED: "nothing_matched",
    wire.ReuseEnd.PREFIX_END: "prefix_end",
    wire.ReuseEnd.KV_WITHOUT_STATE: "kv_without_state",
    wire.ReuseEnd.DISK_READ_FAILED: "disk_read_failed",
}


@dataclass(frozen=True)
class CacheInfo:
    status: str = "unknown"
    matched_tokens: int = 0
    lane: int = -1
    # Tokens whose KV the request read from cached blocks another request
    # computed, past its cached prefix; known once it is done.
    deduplicated_tokens: int = 0
    # What its start found beside the cached prefix (wire.StartEvent): how
    # far the cache matched its prompt's KV, where the state it resumed from
    # was, whether a state past it was lost, and why its reuse stopped
    # (REUSE_ENDS) with that end's tokens: where the matched KV ends at a
    # prefix end, the matched KV past the state, the tokens a failed SSD read
    # would have restored, 0 where nothing matched.
    prefix_tokens: int = 0
    state_source: str | None = None
    lost_state: bool = False
    reuse_end: str | None = None
    reuse_end_tokens: int = 0

    def reuse(self):
        """The usage fields that say what the request reused, beside each
        API's cached tokens."""
        return {
            "prefix_tokens": self.prefix_tokens,
            "state_source": self.state_source,
            "lost_state": self.lost_state,
            "reuse_end": self.reuse_end,
            "reuse_end_tokens": self.reuse_end_tokens,
        }


@dataclass(frozen=True)
class ReasoningRequest:
    """How a chat request asked to reason: the reasoning effort it sent, None
    when absent; the effort its template rendered with, the server's own
    where it sets every request's, else the server's default for an absent
    one and None for the template's own; its chat_template_kwargs
    enable_thinking, None when unset or when the server's effort replaced
    it; and the effort its chat_template_kwargs set, which the template
    renders over the others, None when unset, when the server's effort
    replaced it or when the template does not read it."""

    sent: str | None
    effort: str | None
    enable_thinking: bool | None
    template: str | None = None


@dataclass
class NativeResult:
    reason: str
    prompt_tokens: int
    completion_tokens: int
    start_to_first_token_ms: float
    first_token_to_done_ms: float
    request_wall_ms: float
    prefill_tokens: int = 0
    cache: CacheInfo = field(default_factory=CacheInfo)
    stop_sequence: str | None = None
    first_token_batch_tokens: int = 0
    # Raw option logits for score-only jobs, in requested token order, and
    # the final position's full-vocabulary log-sum-exp and highest logits.
    option_logits: tuple = ()
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    draft_cycles: int = 0
    # The engine ended the response at a bound of its own, short of
    # max_new_tokens: what the SSD cache or memory holds of its context.
    bounded: bool = False
    log_normalizer: float = 0.0
    top_token_ids: tuple = ()
    top_logits: tuple = ()

    @functools.cached_property
    def metrics(self):
        """The per-request metrics every response and log record reports."""
        return metrics_dict(self)


@dataclass
class Job:
    request_id: int
    # Its uint32 words (protocol.RequestFrame.prompt_tokens), unchanged once
    # it is prepared: its request frames hold them too.
    prompt_tokens: array
    max_new_tokens: int
    seed: int
    sampling: wire.SamplingParameters
    deadline: float
    priority: wire.RequestPriority = wire.RequestPriority.NORMAL
    stop_sequences: tuple[str, ...] = ()
    thinking: bool = False
    # Whether the generation prompt opened the model's answer
    # (ChatFormat.answer_opening), as it does for some requests that turn
    # their reasoning off (Frontend._reasoning_off).
    answering: bool = False
    # Whether the response holds none of the reasoning the model writes, as
    # for a request that turned it off (Frontend._reasoning_off): no stop
    # string is searched for in it either (CallbackStreamer).
    reasoning_withheld: bool = False
    # A chat request's reasoning options, which its Started line shows; None
    # for a request without a chat template.
    reasoning: ReasoningRequest | None = None
    # The format a chat request's output is read in; None for a request
    # without a chat template.
    chat_format: ChatFormat | None = None
    # The budget of thinking tokens, its own or the server's, of a request
    # whose generation prompt opens its thinking or whose model opens it
    # itself; None for no cap. The engine is sent its share of the output
    # (NativeBackend._thinking_budget).
    thinking_token_budget: int | None = None
    reasoning_tokens: int = 0
    # The output limit ended the output inside its reasoning: thinking strict
    # thinking cannot finish, which the Done line marks and /status counts
    # (NativeBackend.strict_thinking_stats).
    thinking_open_at_length: bool = False
    events: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    # The failure the server cancelled the job for (NativeBackend.cancel).
    ended_by: APIError | None = None
    tool_policy: ToolPolicy | None = None
    response_validator: object | None = None
    response_format: dict | None = None
    constraint: TokenConstraint | None = None
    cache: CacheInfo = field(default_factory=CacheInfo)
    # The engine's id of the request once the engine has taken it, by which
    # the console's lines name it.
    engine_request_id: int | None = None
    # Image placeholder spans with their grids and digests, and what gives
    # the resized pixels of the image of a span, by its index, which the
    # engine asks for those it encodes (runtime.PixelProvider): it holds the
    # images' sources, which the job lets go of once the request ends, and
    # raises the APIError that ends the request where it cannot.
    image_spans: tuple = ()
    pixel_provider: Callable[[int], bytes] | None = None
    # The bytes of those sources, which the request body budget charges
    # while they are held (retain_for).
    image_source_bytes: int = 0
    # The part of those bytes also held by retained_input.
    retained_image_bytes: int = 0
    public_id: str = ""
    created_at: int = field(default_factory=lambda: int(time.time()))
    # (count, short hash) of the normalized tool list, so the console shows
    # when a client's tool block changes between turns and breaks its prefix.
    tools_signature: tuple | None = None
    # Input an API keeps past preparation for its answer, such as the
    # conversation a stored Responses answer is stored with, charged to the
    # request body budget until the job is released (retain_for).
    retained_input: list | None = None
    # Option token ids of a /v1/score job's labels; empty on ordinary
    # generation and on a read, which produces no output either.
    score_tokens: tuple = ()
    # Trailing prompt tokens of the chat template's generation prompt; zero
    # when unknown.
    generation_prompt_tokens: int = 0
    # Where the prompt's head (a system prompt and tools) ends; zero without
    # one (frontend._head_tokens).
    head_tokens: int = 0
    flags: wire.RequestFlag = wire.RequestFlag(0)
    # The output limit a chat request named, which max_new_tokens is lowered
    # from where the context leaves less room; None where it named none, and
    # for a request without a chat template.
    requested_max_new_tokens: int | None = None
    # The request's cache_salt hashed to 128 bits; zero without one.
    cache_salt: int = 0
    # /v1/score: the labels and options its response reads (scoring.py).
    score_meta: object | None = None
    latency: RequestLatency | None = None

    @property
    def may_call_tools(self):
        """Whether the output may call a tool (offers_calls)."""
        return offers_calls(self.tool_policy)

    @property
    def begun_header(self):
        """What the generation prompt wrote of the header of the model's
        first message, past its header tag (ChatFormat.prompt_opens,
        header_tag), which the output goes on from; None where the prompt
        opened the reasoning or the answer, or the format's messages hold no
        header text."""
        chat_format = self.chat_format
        if (
            chat_format is None
            or chat_format.header_tag is None
            or not chat_format.prompt_opens
            or self.thinking
            or self.answering
        ):
            return None
        return chat_format.prompt_opens.removeprefix(chat_format.header_tag)

    @property
    def output_clamped_to_context(self):
        """Whether the request asked for more output than the context leaves:
        max_new_tokens is then what it leaves."""
        return (
            self.requested_max_new_tokens is not None
            and self.max_new_tokens < self.requested_max_new_tokens
        )


class CallbackStreamer:
    def __init__(
        self,
        tokenizer,
        callback,
        stop_sequences=(),
        on_stop=None,
        tags=(),
        header_tag=None,
        begun_header=None,
        withheld_header=None,
    ):
        self.tokenizer = tokenizer
        self.callback = callback
        self.stops = StopSearch(stop_sequences) if stop_sequences else None
        self.on_stop = on_stop
        self.backend = tokenizer.backend_tokenizer
        # The token of the tag after which a message's header is text, up to
        # the next tag (ChatFormat.header_tag), whether the run being decoded
        # is such a header, as the output's first is where the generation
        # prompt began it (begun_header, what it wrote of it), and the
        # header's text so far. A header is a message's kind or the function
        # its call names, which no client receives as text: the stop
        # sequences are searched for in the text clients receive, not in it,
        # so that a stop such as "user" does not end the output at the header
        # of the answer. Nor are they in the text of a message whose header
        # is withheld_header, which the response withholds (the reasoning's,
        # Job.reasoning_withheld), the run after that header's close.
        self.header_id = (
            None if header_tag is None else self.backend.token_to_id(header_tag)
        )
        self.header = begun_header is not None and self.header_id is not None
        self.header_text = begun_header or ""
        self.withheld_header = withheld_header
        self.withheld = False
        # The tags the text holds as tags, by ID: each of the chat format's
        # tags (ChatFormat.tags) that the tokenizer holds as one token, its
        # visible tags among them, special tokens decoding would leave out;
        # every other special token decodes to nothing. The text is each run
        # of other tokens decoded on its own, then each tag's text
        # (_decode): at a tag, the run before it is finished as that decode
        # finishes it, an unfinished character's bytes as its replacement,
        # and the next run starts a new stream.
        self.visible = {}
        for tag in tags:
            if (token_id := self.backend.token_to_id(tag)) is not None:
                self.visible[token_id] = tag
        # The tags a run's text may spell, which the callback receives
        # marked so that the output's readers take them as text: the model
        # wrote a tag where it wrote the tag's token, as quoting keeps a
        # request's spelled tags text (tokenization.added_tokens).
        self.marker = TagMarker(tag for tag in tags if tag in self.visible.values())
        # The tokens of the run since the last tag, and the pieces of text
        # the stream decoded of them, joined at the run's end so that a token
        # costs the same however long the run is: += on a string an
        # attribute holds copies the string, and a 300,000-token run took
        # about 5 s.
        self.run = []
        self.run_text = []
        self.decode_stream = DecodeStream(skip_special_tokens=True)
        self.token_ids = []
        # Where the text of each of them starts in the output's text, as they
        # decode, and its length so far: the reasoning's count reads the
        # text sent by token (_text).
        self.text_starts = array("I")
        self.text_length = 0
        # The text sent, as the tokens decode, and the text a stop sequence
        # may yet begin in, each piece whether it is a tag's.
        self.emitted = []
        self.pending = collections.deque()
        self.pending_length = 0
        self.stop_sequence = None

    @property
    def pending_text(self):
        return "".join(text for text, _ in self.pending)

    @property
    def text(self):
        """The text sent, unmarked: the pieces emitted, joined where they are
        kept, so that reading it again costs nothing."""
        if len(self.emitted) > 1:
            self.emitted[:] = ["".join(self.emitted)]
        return "".join(self.emitted)

    def _send(self, text, tag=False):
        if not text:
            return
        self.emitted.append(text)
        if text := self.marker.put(text, tag):
            self.callback(text)

    def _flush(self):
        """Send the end of the output held for a tag it might have begun."""
        if text := self.marker.flush():
            self.callback(text)

    def _send_pending(self, length, stop=False):
        """Send the first `length` characters of the text held for the stop
        sequences, each piece as a tag's or not as it came. At a stop
        (`stop`), a tag the stop begins inside is not sent: the text ends
        after the last whole tag before it, as no reader can take part of a
        tag's token as a tag or as text."""
        while length > 0 and self.pending:
            text, tag = self.pending[0]
            if len(text) > length and tag and stop:
                text = text[: self._whole_tags(text, length)]
                self.pending.clear()
                self.pending_length = 0
                self._send(text, tag)
                return
            if len(text) > length:
                self.pending[0] = (text[length:], tag)
                text = text[:length]
            else:
                self.pending.popleft()
            self.pending_length -= len(text)
            self._send(text, tag)
            length -= len(text)

    def _whole_tags(self, text, length):
        """The length of the whole tags `text`, a run of tags, begins with
        within its first `length` characters."""
        at = 0
        while at < length:
            tag = next(
                (tag for tag in self.visible.values() if text.startswith(tag, at)), None
            )
            if tag is None or at + len(tag) > length:
                break
            at += len(tag)
        return at

    def _emit(self, text, tag=False):
        if not text or self.stop_sequence is not None:
            return
        self.text_length += len(text)
        if self.stops is None:
            self._send(text, tag)
            return
        # A piece joins the one before it where both are tags or both text,
        # so that text held for a long stop is one piece.
        if self.pending and self.pending[-1][1] == tag:
            self.pending[-1] = (self.pending[-1][0] + text, tag)
        else:
            self.pending.append((text, tag))
        self.pending_length += len(text)
        if (self.header or self.withheld) and not tag:
            # A header's text, or a withheld message's, is not searched, and
            # no stop goes on through it: what was held for one that began
            # before it is sent.
            # Read only to tell the withheld header, as far as its length.
            if self.header and self.withheld_header is not None:
                if len(self.header_text) <= len(self.withheld_header):
                    self.header_text += text
            self.stops.reset()
            self._send_pending(self.pending_length)
            return
        found = self.stops.search(text)
        if found is not None:
            self.stop_sequence, back = found
            self._send_pending(self.pending_length - back, stop=True)
            self.pending.clear()
            self.pending_length = 0
            self._flush()
            if self.on_stop is not None:
                self.on_stop()
            return
        self._send_pending(self.pending_length - self.stops.held)

    def put_tokens(self, token_ids):
        if self.stop_sequence is not None:
            return
        for token_id in token_ids:
            token_id = int(token_id)
            tag_text = self.visible.get(token_id)
            if tag_text is not None:
                # What the run before the tag still holds is its own tokens'
                # text, before the tag's.
                self._end_run()
            self.token_ids.append(token_id)
            self.text_starts.append(self.text_length)
            if tag_text is not None:
                self._emit(tag_text, tag=True)
                # The run after the tag that opens a message is its header,
                # and the run after a header's close that message's text.
                self.withheld = self.header and self.header_text == self.withheld_header
                self.header = token_id == self.header_id
                self.header_text = ""
                if self.stop_sequence is not None:
                    break
                continue
            if self.visible:
                self.run.append(token_id)
            if self.decode_stream is None:
                continue
            try:
                text = self.decode_stream.step(self.backend, token_id)
            except Exception as error:
                # tokenizers raises a plain Exception with this message when an
                # incremental decode cannot continue; fall back to decoding the
                # whole sequence at the end.
                if not str(error).startswith("Invalid prefix encountered"):
                    raise
                self.decode_stream = None
                continue
            if text:
                if self.visible:
                    self.run_text.append(text)
                self._emit(text)
                if self.stop_sequence is not None:
                    break

    def _end_run(self):
        """Finish the run before a visible tag as _decode decodes it, and
        start a new stream for the run after it."""
        decoded = self._decode_run(self.run)
        sent = "".join(self.run_text)
        if not decoded.startswith(sent):
            raise RuntimeError("incremental tokenizer output diverged")
        self._emit(decoded[len(sent) :])
        self.run, self.run_text = [], []
        self.decode_stream = DecodeStream(skip_special_tokens=True)

    def end(self):
        if self.stop_sequence is not None:
            return
        decoded = self._decode(self.token_ids)
        handled = self.text + self.pending_text
        if not decoded.startswith(handled):
            raise RuntimeError("incremental tokenizer output diverged")
        # Bytes of a multi-byte character the output ends inside decode to
        # U+FFFD; DecodeStream held them back for the rest. Drop the trailing
        # U+FFFD; one that text follows stays.
        self._emit(decoded[len(handled) :].rstrip("\ufffd"))
        if self.stop_sequence is None:
            self._send_pending(self.pending_length)
            self._flush()

    def _decode(self, token_ids):
        """The text of token_ids, each visible tag as its text between the
        runs of other tokens, decoded without the other special tokens."""
        if not self.visible:
            return self._decode_run(token_ids)
        text, run = [], []
        for token_id in token_ids:
            if token_id in self.visible:
                text += [self._decode_run(run), self.visible[token_id]]
                run = []
            else:
                run.append(token_id)
        return "".join([*text, self._decode_run(run)])

    def _decode_run(self, token_ids):
        return self.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def count_reasoning_tokens(
        self, chat_format, thinking, tool_calls=False, answering=False
    ):
        """The reasoning's tokens, as ReasoningSplitter and the projector read
        the text: from the start of the output where the generation prompt
        opened the reasoning (thinking), or after the model's own opening of
        it (chat_format.think_start_ids), to its close, or to an opening of a
        call there that names no function, but for the calls the model opens
        in it (chat_format.calls_in_reasoning) and the whitespace around them;
        where the format's reasoning returns after text, those inside each
        of its reasoning blocks, each the message whose header is the
        reasoning's (_opens_reasoning), from the first that follows the answer
        where the generation prompt opened that (answering); none for a
        request without a chat format."""
        return self._reasoning(chat_format, thinking, tool_calls, answering)[0]

    def reasoning_open(self, chat_format, thinking, tool_calls=False, answering=False):
        """Whether the output ends inside its reasoning, as
        count_reasoning_tokens reads it."""
        return self._reasoning(chat_format, thinking, tool_calls, answering)[1]

    def _reasoning(self, chat_format, thinking, tool_calls, answering=False):
        """The reasoning's tokens (count_reasoning_tokens), and whether the
        output ends inside it."""
        if chat_format is None:
            return 0, False
        opening = chat_format.think_start_ids
        if chat_format.reasoning_returns:
            call_tag = chat_format.call_syntax.call_tag
            # What the generation prompt wrote of the first message's header,
            # unless it opened the reasoning or the answer; None once that
            # message is read.
            written = (
                None
                if thinking or answering
                else chat_format.prompt_opens[len(call_tag) :]
            )
            count, index, inside = 0, 0, thinking
            while index < len(self.token_ids):
                if inside:
                    inside = self.token_ids[index] != chat_format.think_end_id
                    count += inside
                    index += 1
                elif written or self.token_ids[index] == chat_format.call_open_id:
                    # A header the prompt began goes on at this token, and
                    # one the model opens after its opening tag's.
                    start = index if written else index + 1
                    inside, index = self._opens_reasoning(
                        chat_format, start, written or ""
                    )
                    written = None
                else:
                    index += 1
            return count, inside
        if thinking:
            start = 0
        elif opening and tuple(self.token_ids[: len(opening)]) == opening:
            start = len(opening)
        else:
            return 0, False
        syntax = chat_format.call_syntax
        calls = tool_calls and chat_format.calls_in_reasoning
        count, index, interrupted = 0, start, False

        def run():
            """The tokens since `start`, after a call none where they hold no
            visible text."""
            blank = interrupted and not self._text(start, index).strip()
            return 0 if blank else index - start

        while index < len(self.token_ids):
            token = self.token_ids[index]
            if token == chat_format.think_end_id:
                return count + run(), False
            if (
                calls
                and token == chat_format.call_open_id
                and self._opens_call(index, syntax.call_open)
            ):
                count += run()
                texts = (
                    self._text(at, at + 1) for at in range(index, len(self.token_ids))
                )
                read, goes_on = read_call(texts, syntax, chat_format.think_close)
                if not goes_on:
                    return count, False
                start = index = index + read
                interrupted = True
            else:
                index += 1
        last = run()
        return count + last, last > 0 or not interrupted

    def _opens_reasoning(self, chat_format, index, written):
        """Whether the message whose header goes on at the token at `index`,
        after `written` of it, is reasoning, and where reading goes on. Its
        header is the text after the tag that opens a message, through the
        first token that holds a "<" (_name_end), and the message is
        reasoning where that is the reasoning's kind, think_open after its
        opening tag, or a name and then that kind, as ReasoningSplitter
        reads a message. Reading goes on past the header then, and otherwise
        at the token that ended it, which may open a message itself."""
        end = self._name_end(index)
        header = written + self._text(index, end + 1)
        kind = chat_format.think_open.removeprefix(chat_format.call_syntax.call_tag)
        if kind in (header, header[header.find("<") :] if "<" in header else ""):
            return True, end + 1
        return False, end

    def _name_end(self, index):
        """Where the name of a message that may begin at `index` ends, as
        ReasoningSplitter reads one: at the first token whose text takes it
        to a "<" or past MAX_NAME_LENGTH characters, read from as few tokens
        as decide it."""
        for end in range(index, len(self.token_ids)):
            text = self._text(index, end + 1)
            if "<" in text or len(text) > MAX_NAME_LENGTH:
                return end
        return len(self.token_ids)

    def _opens_call(self, index, call_open):
        """Whether the text from the call-open token at `index` on begins
        call_open, read from as few tokens as decide it."""
        text = ""
        for end in range(index + 1, len(self.token_ids) + 1):
            text = self._text(index, end)
            if len(text) >= len(call_open) or not call_open.startswith(text):
                break
        return text.startswith(call_open)

    def _text(self, start, stop):
        """The text of the tokens from `start` to `stop` as the output's
        readers read it: the text sent of them, with the marks it was sent
        with (TagMarker.marked), and none of a token whose text a stop
        sequence kept from them."""
        starts = self.text_starts
        return self.marker.marked(
            self.text,
            starts[start] if start < len(starts) else self.text_length,
            starts[stop] if stop < len(starts) else self.text_length,
        )


@dataclass
class _JobState:
    job: Job
    streamer: CallbackStreamer
    call: object | None = None
    terminal_enqueued: bool = False
    detached: bool = False
    shutdown_requested: bool = False
    first_token_batch_tokens: int = 0
    # Whether the engine has started it (its StartEvent): a drain lets such
    # a request finish and ends one still waiting (NativeBackend.drain). A
    # re-run is not started until the restarted engine starts it.
    started: bool = False
    # Whether its client has had its start: a re-run's start is not sent
    # again.
    start_sent: bool = False
    # Set when the request is resubmitted to a restarted engine; a request is
    # re-run at most once.
    retried: bool = False
    # The last prompt progress forwarded, which a re-run's progress must pass.
    progress_forwarded: int = 0
    # Whether the engine sent it tokens: one with output is not re-run. Set
    # as the reader takes them (_call_event), before the grammar or the
    # streamer does, either of which may fail or wait.
    output_began: bool = False

    def detach(self):
        self.detached = True
        self.call = None
        self.streamer.on_stop = None
        # The engine asks for no more of its images' pixels.
        self.job.pixel_provider = None


def _failure_code(error):
    """How an engine failed (supervision.EngineFailure): the code its
    failure carries, engine_unhealthy for one the runtime did not class."""
    if isinstance(
        error, (engine_runtime.EngineUnhealthy, engine_runtime.ProtocolFatal)
    ):
        return error.code
    return "engine_unhealthy"


def _fit_to_context(job, context):
    """Fit a job prepared for one engine's context to `context`, a relaunched
    engine's, as the frontend fits a request to the context it prepares for:
    its output to the room its prompt leaves, which the thinking's share
    (NativeBackend._thinking_budget) and output_clamped_to_context follow.
    Returns the error a request prepared now would get where its prompt no
    longer fits, else None."""
    prompt = len(job.prompt_tokens)
    # A generation needs room for a token past its prompt; a scoring job
    # reads the logits where its prompt ends.
    most = context if job.score_tokens else context - 1
    if prompt > most:
        return ContextLengthError(prompt, most)
    job.max_new_tokens = min(job.max_new_tokens, context - prompt)
    return None


class NativeBackend:
    """Write admitted requests directly to native inference.

    A CPU finalizer runs tokenizer flushes and request logging off the reader
    thread.
    """

    _FINISH_NAMES = {
        wire.FinishReason.STOP: "stop",
        wire.FinishReason.LENGTH: "length",
        wire.FinishReason.CANCELLED: "cancelled",
    }

    def __init__(self, runtime, tokenizer, request_logger, thinking_end=None):
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.request_logger = request_logger
        # What the engine selects where a thinking budget runs out
        # (thinking_end_tokens); None for the close of thinking alone, in
        # each job's chat format.
        self.thinking_end = thinking_end
        self.active = {}
        # Admitted requests whose engine failed before their first token,
        # waiting under self.lock for the relaunch that resubmits them, by
        # request id; they stay in self.active.
        self.parked = {}
        # Once recovery abandons a generation, a late terminal must
        # not park its job for a later relaunch.
        self.last_abandoned_generation = -1
        self.closing = False
        # Set by drain(): no request is admitted any more, and those running
        # may finish; `drained` is told whenever `active` empties.
        self.draining = False
        self.lock = threading.RLock()
        self.drained = threading.Condition(self.lock)
        self.status_snapshot = None
        self.status_snapshot_at = None
        # Since when the engine loop has left status probes unanswered.
        self.status_unanswered_since = None
        # Recovery state, under self.lock: the one background worker, when a
        # relaunch is owed (monotonic), whether a status refresh is owed, when
        # to relaunch after a failure, and why relaunching stopped for good.
        self.recovery = None
        self.restart_due = None
        self.refresh_due = False
        self.policy = supervision.RestartPolicy()
        self.stop_reason = None
        # The requests refused for having been in flight at two engine
        # failures in a row, and the last engine failure, until its engine has
        # exited and it is counted (_count_failure).
        self.quarantine = supervision.Quarantine()
        self.failure_to_count = None
        # Set by close() to cut a relaunch's backoff short.
        self.wakeup = threading.Event()
        # Called once relaunching has stopped for good, with stop_reason,
        # without the lock: the server then exits (server.main).
        self.on_stopped: Callable[[str], None] | None = None
        # Who follows the engine (follow), what it was last told, and the
        # lock one caller at a time reads the engine's state and tells it
        # under.
        self.follower: Callable[[bool], None] | None = None
        self.told_recovering = False
        self.telling = threading.Lock()
        # Why the engine cannot serve: its failure, the last failed restart or
        # why restarts stopped.
        self.engine_error = None
        # The requests that ended with strict thinking, and those the output
        # limit ended inside their thinking, whatever their mode, since the
        # server started (strict_thinking_stats).
        self.thinking_counts = {"requests": 0, "thinking_open_at_length": 0}
        self.thinking_counts_lock = threading.Lock()
        self.terminals = queue.Queue()
        self.finalizer = threading.Thread(
            target=self._finalize_loop,
            name="splash-http-finalizer",
            daemon=True,
        )
        self.finalizer.start()
        runtime.on_engine_failure = self._engine_failed

    def _engine_failed(self, error, served_seconds, started, exit_status):
        """The runtime's failure listener (engine_runtime.FailureListener): an
        engine that reached Ready failed after serving for `served_seconds`."""
        self._failed(
            "Engine failed",
            supervision.EngineFailure(
                _failure_code(error),
                str(error),
                served_seconds,
                started=started,
                exit_status=exit_status,
            ),
        )

    def _failed(self, event, failure):
        # Clients get the reason with every refusal until a status succeeds.
        with self.lock:
            if self.closing or self.stop_reason is not None:
                return
            self.engine_error = failure.message
            if self.status_snapshot is not None:
                # A failed engine's readiness is no longer evidence.
                self.status_snapshot["ready"] = False
            stranded = []
            if self._served_only_reruns_locked():
                # A failure while the engine ran only re-runs counts toward
                # neither the crash loop nor the quarantine, and is relaunched
                # at once: each request is re-run once, so it cannot loop, and
                # a request re-run beside the one that failed the engine is
                # not one its client sent again.
                self.restart_due = time.monotonic()
            else:
                if failure.exit_status is not None:
                    self.failure_to_count = failure
                delay = self.policy.after(failure)
                if delay is None:
                    stranded = self._stop_restarting_locked(self._stop_message(failure))
                else:
                    self.restart_due = time.monotonic() + delay
            stopped = self.stop_reason
            self._ensure_recovery_locked()
        self._tell()
        print_status(f"{event} · {failure.message}", error=True)
        if stopped is not None:
            print_status(f"Engine stopped · {stopped}", error=True)
            self._end_parked(stranded, APIError(500, stopped, "engine_failed"))
            if self.on_stopped is not None:
                self.on_stopped(stopped)

    def _closed_error_locked(self):
        """What a request gets from a server closing: why its engine stopped
        for good, where that is why it closes."""
        if self.stop_reason is not None:
            return APIError(500, self.stop_reason, "engine_failed")
        return APIError(503, "server is shutting down", "server_shutdown")

    def _stop_message(self, failure):
        """Why relaunching stopped after `failure`, and what to do."""
        kind = failure.start.kind if failure.start is not None else None
        if kind is wire.StartFailureKind.COMMAND_MEMORY:
            return (
                "the engine's start ran out of GPU memory another process holds "
                "(another Splash server?); Splash stopped restarting it. Quit that "
                "process, then start the Splash server again."
            )
        if kind is wire.StartFailureKind.MODEL:
            return (
                f"the model's files can no longer be served ({failure.message}); "
                "Splash stopped restarting the engine. Restore or reinstall the "
                "model, then start the Splash server again."
            )
        if failure.launch:
            # A missing executable stays missing: no crash trace or restart
            # helps, only the current installation, which its message names.
            return f"Splash stopped restarting the engine: {failure.message}."
        cause = (
            failure.message
            if supervision.permanent(failure)
            else f"it failed {supervision.CRASH_LOOP_FAILURES} times in a row, each "
            f"within {self.policy.thresholds.short_lived:.0f} s of starting "
            f"({failure.message})"
        )
        # The runtime writes the crash trace of an engine that was Ready
        # before it reports that engine's failure to the listener, and none
        # for a start that fails: the trace is the last served engine's.
        trace = self.runtime.last_crash_trace
        return (
            f"Splash stopped restarting the engine: {cause}. "
            + (
                f"Crash trace: {trace}. "
                if trace
                else "Set SPLASH_CRASH_TRACE=1 to record a crash trace. "
            )
            + "Start the Splash server again after fixing the cause."
        )

    def _served_only_reruns_locked(self):
        """Whether the failed engine had requests in service and every one was
        a re-run (_failed).

        The listener runs before the failed engine's calls complete, so its
        requests are the active ones without a queued terminal; parked ones
        have theirs. O(active), on an engine failure only."""
        serving = False
        for state in self.active.values():
            if state.terminal_enqueued:
                continue
            if not state.retried:
                return False
            serving = True
        return serving

    def follow(self, follower):
        """Tell `follower` whether the engine is recovering, True from an
        engine's failure until the engine relaunched in its place serves,
        each time that changes from now on, and at once of a failure before
        now. It is called without the backend's lock, on the thread the
        change came on, which may be the failed engine's reader: it must not
        block. A backend that closes or stops relaunching tells it no more:
        the server's end is the server's to say."""
        with self.telling:
            self.follower = follower
        self._tell()

    def _tell(self):
        """Tell the follower whether a relaunch is owed, where that differs
        from what it was last told. A failure sets it on the thread that saw
        the failure and a relaunch clears it on the recovery worker, so the
        two may come in either order: each reads the state and tells it under
        one lock, and the last word told is then of the latest change. One
        that waits for the lock returns once the word before it was told."""
        with self.telling:
            with self.lock:
                if self.closing or self.stop_reason is not None:
                    return
                recovering = self.restart_due is not None
            if self.follower is None or recovering == self.told_recovering:
                return
            self.told_recovering = recovering
            self.follower(recovering)

    def _stop_restarting_locked(self, message):
        """Stop relaunching for good: the server exits once _failed has said
        why (on_stopped). Returns the parked requests, detached, whose
        terminal the caller puts once it has released the lock."""
        self.restart_due = None
        self.stop_reason = message
        self.engine_error = message
        return self._drain_parked_locked()

    def _drain_parked_locked(self):
        """Detach and return every request waiting for its re-run."""
        parked = list(self.parked.values())
        self.parked.clear()
        for state in parked:
            self._detach_locked(state)
        return parked

    def _end_parked(self, states, error):
        """Record requests parked for a re-run that never runs, dropped while
        they wait or refused at the re-run's admission, and end each with
        `error`; outside the lock, as the record logs. Without one its client
        cancelled it, and it ends as a cancelled run does: done, cancelled,
        with its failed run's input and cache, no output, and no timings,
        which only the engine measures."""
        for state in states:
            job = state.job
            result = None
            if error is None:
                result = NativeResult(
                    "cancelled",
                    len(job.prompt_tokens),
                    0,
                    math.nan,
                    math.nan,
                    math.nan,
                    cache=job.cache,
                )
            # Named by the engine's id of its failed run, as its Started and
            # Retry lines named it, so the line ends that run: the app reads
            # an error naming no request as a refusal of its own.
            self._record(
                job, result=result, error=error, request_id=job.engine_request_id
            )
            job.events.put(("error", error) if result is None else ("done", result))

    def _ensure_recovery_locked(self):
        """Start the recovery worker when work is owed and none runs.

        Whoever finds work owed calls this, so a worker that failed to start
        is started by the next probe or request."""
        if (
            self.closing
            or self.draining
            or self.stop_reason is not None
            or (self.restart_due is None and not self.refresh_due)
            or (self.recovery is not None and self.recovery.is_alive())
        ):
            return
        try:
            worker = threading.Thread(
                target=self._recover,
                name="splash-engine-recovery",
                daemon=True,
            )
            worker.start()
        except RuntimeError:
            # A later probe can retry. A refresh still returns stale status.
            # Without a worker to relaunch a failed engine, no request from
            # this generation may park for a retry.
            if self.restart_due is not None:
                self.last_abandoned_generation = self.runtime.restart_count
        else:
            self.recovery = worker

    def _recover(self):
        """Run owed relaunches, then owed status refreshes, until none is
        owed."""
        while True:
            with self.lock:
                if self.closing or self.draining or self.stop_reason is not None:
                    self.recovery = None
                    return
                due = self.restart_due
                refresh = due is None and self.refresh_due
                if refresh:
                    self.refresh_due = False
                elif due is None:
                    self.recovery = None
                    return
            if due is not None:
                # The failure's thread tells the follower too, but this
                # worker, started under the lock before that thread tells it,
                # may come first: no relaunch begins before it is told.
                self._tell()
                self._relaunch(due)
                continue
            try:
                restarts = self.runtime.restart_count
                event = self.runtime.status(
                    timeout=self.policy.thresholds.status_answer,
                    fail_unanswered=True,
                )
                self._cache_status(self._decode_status_event(event), restarts)
            except Exception as error:
                # The snapshot stays. A refresh left unanswered has failed its
                # engine, whose relaunch is now owed; after any other failure
                # no status request is left waiting.
                if not isinstance(error, TimeoutError):
                    with self.lock:
                        self.status_unanswered_since = None

    def _count_failure(self):
        """Count the last engine failure toward the quarantine once its engine
        has exited, which it waits for at most the stop grace, and before the
        relaunch admits requests: how the engine exited decides whether a
        request it ran may have caused the failure
        (supervision.request_caused). Its output may end before its exit
        status is there to read."""
        with self.lock:
            failure = self.failure_to_count
            self.failure_to_count = None
        if failure is None or not supervision.request_caused(
            failure.code, failure.exit_status()
        ):
            return
        refused = self.quarantine.after(failure.started)
        if refused:
            print_status(
                f"Quarantine · {len(refused)} request"
                f"{'' if len(refused) == 1 else 's'} in flight at two engine "
                "failures in a row refused for an hour",
                error=True,
            )

    def _relaunch(self, due):
        self._count_failure()
        try:
            # Waiting for the old engine is not a failed start. Do not spend
            # the crash-loop budget, spin up more launch attempts or keep
            # clients parked behind an engine that outlived SIGKILL. A launch
            # that returns during the wait publishes its engine, which is
            # waited for in turn, by its own stop budget.
            while not self.runtime.wait_for_failed_exit():
                with self.lock:
                    self.last_abandoned_generation = self.runtime.restart_count
                    stranded = self._drain_parked_locked()
                    error = self._recovery_error_locked(admitted=True)
                print_status(
                    "Engine recovery blocked · previous engine has not exited; "
                    "waiting before launching its replacement",
                    error=True,
                )
                self._end_parked(stranded, error)
                while self.runtime.exit_overdue:
                    if self.wakeup.wait(1.0):
                        return
            # Backoff delays the next start, never the previous stop.
            if self.wakeup.wait(max(0.0, due - time.monotonic())):
                return
            # It returns once the engine is Ready. The failure listener counts
            # a failure after Ready, even one before wait_ready returns.
            self.runtime.wait_ready()
        except Exception as error:
            self._failed(
                "Engine restart failed",
                supervision.EngineFailure(
                    _failure_code(error),
                    str(error),
                    0.0,
                    start=error.event
                    if isinstance(error, engine_runtime.EngineStartFailed)
                    else None,
                    launch=isinstance(error, engine_runtime.EngineLaunchFailed),
                ),
            )
            return
        with self.lock, self.runtime.serving_held() as serving:
            # Only an engine that serves claims them: alive and unfenced, read
            # with the runtime's state lock held until every fit is decided, so
            # a failure cannot fence it in between (the runtime calls its
            # listener outside that lock, so taking it under self.lock is safe).
            # One that exited after Ready, its failure not yet reported, leaves
            # them parked, neither fitted to its context nor sent to it, for
            # the relaunch its failure owes. A failure after Ready may already
            # owe the next relaunch, which then resubmits them.
            claim = self.restart_due == due and serving
            if self.restart_due == due:
                self.restart_due = None
            reruns, unfit = self._claim_parked_locked() if claim else ([], [])
            self.refresh_due = True
        # Told before the re-runs are written: a write may wait on the engine.
        self._tell()
        self._rerun(reruns, unfit)

    def _claim_parked_locked(self):
        """Take the parked requests for their re-runs on the engine that
        serves: returns the re-runs, and those past its context, detached,
        with their errors. They were fitted to the context of the engine
        before, and a relaunch whose plan holds less serves less, refusing a
        request past it: each is fitted to this engine's."""
        context = self.runtime.capabilities.max_context_tokens
        reruns = []
        unfit = []
        for state in self.parked.values():
            state.retried = True
            error = _fit_to_context(state.job, context)
            if error is None:
                reruns.append(state)
            else:
                self._detach_locked(state)
                unfit.append((state, error))
        self.parked.clear()
        return reruns, unfit

    def _rerun(self, reruns, unfit):
        """End the claimed requests past the context and write the re-runs,
        outside the lock: a write may wait on the engine."""
        for state, error in unfit:
            self._end_parked([state], error)
        for state in reruns:
            # The request is rebuilt, never stored: a parked job carried no
            # pixels, and its prompt is the job's own.
            self._admit(state, self._generation_request(state.job))

    def _recovery_retry_after_locked(self):
        """The Retry-After of a refusal while the engine restarts: the seconds
        until the next bound on the relaunched engine's start still ahead. It
        should be Ready as long after its spawn as the engine before took to
        start; past that it waits for memory the host or Metal refused, up to
        the start retry window more; past that the start timeout ends it.
        Before the spawn, while the relaunch waits for its backoff or for the
        engine before to exit, it is as long after the later of now and the
        time the relaunch is due; a relaunch not owed yet, before the failure
        listener has run, is due now. At least 1, and at most
        supervision.RETRY_AFTER_LIMIT_SECONDS.

        The wait is worked out from differences of the clock, never as a
        time on it less now: near a power of two of the clock, now + start
        rounds, and now + 20 - now came to 20.00000000000003, which the
        ceiling made 21 (CI, 12-02)."""
        now = time.monotonic()
        start = self.runtime.last_start_seconds
        spawned = self.runtime.spawned_at
        if spawned is None:
            late = 0.0 if self.restart_due is None else self.restart_due - now
            wait = max(late, 0.0) + start
        else:
            since = now - spawned
            waits = (
                start - since,
                start + self.policy.thresholds.start_retry_window - since,
                supervision.START_TIMEOUT_SECONDS - since,
            )
            wait = next((each for each in waits if each > 0), 0.0)
        return min(max(math.ceil(wait), 1), supervision.RETRY_AFTER_LIMIT_SECONDS)

    def refusal(self):
        """The error a request not yet admitted gets now; None while the
        engine serves."""
        with self.lock:
            if self.closing or self.draining or self.stop_reason is not None:
                return self._closed_error_locked()
            self._ensure_recovery_locked()
            if self.runtime.ready:
                return None
            return self._recovery_error_locked(admitted=False)

    def _recovery_error_locked(self, *, admitted):
        code = "runtime_unavailable" if admitted else "engine_recovering"
        if self.runtime.exit_overdue:
            message = (
                "engine recovery is blocked because the previous engine has not "
                "exited. Check /health and retry when /ready returns 200"
            )
        elif admitted:
            message = "the inference engine stopped unexpectedly. Retry the request"
        else:
            message = "engine is recovering; retry shortly"
            if self.engine_error:
                message += f" (last failure: {self.engine_error})"
        return APIError(503, message, code, self._recovery_retry_after_locked())

    def is_ready(self):
        # A server that admits nothing, draining for a stop or closing, is
        # not ready; else the engine's own ready folds in memory pressure and
        # Metal health.
        with self.lock:
            if self.draining or self.closing:
                return False
        return self.status()["ready"] is True

    @staticmethod
    def _decode_status_event(event):
        snapshot = json_codec.loads(event.json)
        if (
            not isinstance(snapshot, dict)
            or snapshot.get("schema_version") != wire.STATUS_SCHEMA_VERSION
        ):
            raise ValueError("native status does not match the current schema")
        return snapshot

    def _cache_status(self, snapshot, restarts):
        """Cache `snapshot` unless the engine that answered it has failed or
        been replaced since `restarts` was read; return whether it was cached."""
        with self.lock:
            # An answer from an engine that has failed since is no evidence,
            # even once a relaunched one serves. Ready is read first, so an
            # unchanged count means the engine found Ready is the one that
            # answered.
            if (
                self.closing
                or not self.runtime.ready
                or self.runtime.restart_count != restarts
            ):
                return False
            self.status_snapshot = copy.deepcopy(snapshot)
            self.status_snapshot_at = time.monotonic()
            self.status_unanswered_since = None
            restarted = self.engine_error is not None
            self.engine_error = None
        if restarted:
            print_status("Engine restarted")
        return True

    def status(self, timeout=supervision.STATUS_PROBE_SECONDS):
        stale_error = None
        stale_age_ms = None
        with self.lock:
            # The worker refreshes status unless a relaunch is owed. A probe
            # would wait behind its request in a busy loop.
            refresh_pending = (
                self.recovery is not None
                and self.restart_due is None
                and self.status_snapshot is not None
            )
        try:
            if refresh_pending:
                raise TimeoutError("native status refresh is pending")
            restarts = self.runtime.restart_count
            event = self.runtime.status(timeout=timeout)
            snapshot = self._decode_status_event(event)
        except Exception as error:
            stale_error = error
            busy = isinstance(error, TimeoutError)
            now = time.monotonic()
            with self.lock:
                snapshot = copy.deepcopy(self.status_snapshot)
                captured_at = self.status_snapshot_at
                transport_ready = not self.closing and self.runtime.ready
                # A probe skipped behind the refresh sent nothing to answer.
                if busy and not refresh_pending:
                    if self.status_unanswered_since is None:
                        self.status_unanswered_since = now
                    # The refresh waits as long as a busy loop may take, and
                    # fails the engine of a loop that never answers.
                    if transport_ready:
                        self.refresh_due = True
                unanswered = self.status_unanswered_since
                self._ensure_recovery_locked()
            if snapshot is None or captured_at is None:
                snapshot = {
                    "schema_version": wire.STATUS_SCHEMA_VERSION,
                    "ready": False,
                }
            else:
                stale_age_ms = max(0.0, (now - captured_at) * 1000.0)
                # A busy loop keeps its last readiness until it has left a
                # status request unanswered as long as a refresh waits for one;
                # any other failure is not evidence of readiness.
                snapshot["ready"] = (
                    busy
                    and snapshot.get("ready") is True
                    and (
                        unanswered is None
                        or now - unanswered < self.policy.thresholds.status_answer
                    )
                )
        else:
            if not self._cache_status(snapshot, restarts):
                snapshot["ready"] = False
        with self.lock:
            transport_ready = not self.closing and self.runtime.ready
            engine_error = self.engine_error
            stopped = self.stop_reason is not None
        snapshot["transport"] = {
            "ready": transport_ready,
            "recovering": not self.closing and not stopped and not transport_ready,
            "stopped": stopped,
            "pending": self.runtime.pending_count,
            "pending_limit": self.runtime.pending_limit,
            "restarts": self.runtime.restart_count,
            "last_crash_trace": self.runtime.last_crash_trace,
            "status_stale": stale_error is not None,
            "status_age_ms": (
                0.0 if stale_error is None or stale_age_ms is None else stale_age_ms
            ),
        }
        if stale_error is not None:
            snapshot["transport"]["error"] = engine_error or str(stale_error)
        if not transport_ready:
            snapshot["ready"] = False
        return snapshot

    @staticmethod
    def _mask_provider(job):
        if job.constraint is None:
            return None

        def provide(event):
            # runtime sends the simulated context, not merely draft
            # proposals: nothing for the initial mask, then a verify block's
            # tree, the pending anchor its root. TokenConstraint returns the
            # mask before the first simulated token and after each token's
            # path, and the tokens the grammar forces after each.
            return job.constraint.masks(event.simulation_tokens, event.parents)

        return provide

    def _generation_request(self, job):
        constraint = (
            wire.ConstraintMode.TOKEN_MASK
            if job.constraint is not None
            else wire.ConstraintMode.NONE
        )
        budget = self._thinking_budget(job)
        flags = job.flags
        # A read says so: validation runs wherever a frame is serialized,
        # these frames to the engine included. A job that generates nothing
        # and resolves no labels is a read; HTTP jobs carry no client frame
        # to inherit the mark from, so the mark comes from the job itself.
        if not job.max_new_tokens and not job.score_tokens:
            flags |= int(wire.RequestFlag.READ_PROMPT)
        # The budget counts every block a model whose reasoning returns after
        # text opens, each at its whole header where its opening is one.
        if budget is not None and job.chat_format.reasoning_returns:
            flags |= wire.RequestFlag.THINKING_RETURNS
        if budget is not None and job.chat_format.think_header_ids:
            flags |= wire.RequestFlag.THINKING_HEADER
        frame = wire.RequestFrame(
            request_id=0,
            priority=job.priority,
            absolute_deadline_unix_micros=0,
            remaining_deadline_micros=0,
            logical_max_output_tokens=job.max_new_tokens,
            prompt_tokens=job.prompt_tokens,
            sampling=job.sampling,
            seed=job.seed,
            constraint=constraint,
            image_spans=job.image_spans,
            score_tokens=job.score_tokens,
            generation_prompt_tokens=job.generation_prompt_tokens,
            flags=flags,
            cache_salt=job.cache_salt,
            thinking_budget=budget,
            head_tokens=job.head_tokens,
        )
        return engine_runtime.GenerationRequest(
            frame,
            job.deadline,
            self._mask_provider(job),
            wire.request_fingerprint(frame),
            job.pixel_provider,
        )

    def _thinking_budget(self, job):
        """The engine's cutoff of the thinking a job generates in, which it
        ends with the server's thinking end: the budget's share of the output,
        taken as the frame is written, since a relaunch serving less context
        lowers a waiting job's output (_fit_to_context). The engine's thinking
        ends at its close or, where a call may follow and the model may open
        one in its reasoning, at any call-open token, while the reasoning goes
        on after a stray call-open token and after a call
        (count_reasoning_tokens): either ends the engine's count, and the
        reasoning can then run past the budget."""
        budget, max_new = job.thinking_token_budget, job.max_new_tokens
        requested = job.requested_max_new_tokens
        if budget is not None and requested is not None:
            # Where the context leaves less room than the request's limit, the
            # thinking keeps its share of that room, and the answer the rest; a
            # limit past the budget plus the room counts as the budget plus the
            # room.
            budget = budget * max_new // min(requested, budget + max_new)
        # A model that opens the reasoning itself spends the opening's tokens
        # before the budget counts, unless the generation prompt opened it,
        # but for those the prompt wrote of a header it begins
        # (prompt_opens). A budget the output limit reaches first closes
        # nothing; strict thinking still needs the end its thinking stops at,
        # under a budget of the whole output.
        chat_format = job.chat_format
        opening = 0
        if budget is not None and not job.thinking:
            opening = len(chat_format.budget_start_ids)
            if chat_format.prompt_opens:
                opening -= _begun(job.prompt_tokens, chat_format.budget_start_ids)
        if budget is None or budget + opening >= max_new:
            if not job.flags & wire.RequestFlag.STRICT_THINKING:
                return None
            budget = max_new
        return wire.ThinkingBudget(
            budget,
            self.thinking_end or (chat_format.think_end_id,),
            chat_format.call_open_id
            if job.may_call_tools and chat_format.calls_in_reasoning
            else chat_format.think_end_id,
            chat_format.budget_start_ids,
        )

    def release_weights(self, timeout=5.0):
        """Asks the engine to give its weights back now; returns its status.

        It releases them only while no request is in service and no restore is
        under way, with `--idle-release off` too; the returned snapshot's
        `weights` says whether they are released: `released` and not
        `restoring`. The next request restores the weights as after the idle
        release.
        """
        return self._ask_engine(self.runtime.release_weights, timeout)

    def set_gpu_share(self, percent, timeout=5.0):
        """Sets the share of the time the engine keeps the GPU at work, in
        percent, from its next command on, and for each engine started after
        it; returns its status, whose `gpu_share` reports it, or None where
        the engine has the share but did not answer within `timeout`: it
        takes it once its command ends."""
        return self._ask_engine(
            lambda timeout: self.runtime.set_gpu_share(percent, timeout=timeout),
            timeout,
        )

    def _ask_engine(self, ask, timeout):
        """Asks the engine through `ask`, a runtime call that takes the
        timeout, and returns the status it answers with (None where `ask`
        returns None); a 503 where it does not answer in time."""
        with self.lock:
            if self.closing:
                raise self._closed_error_locked()
        restarts = self.runtime.restart_count
        try:
            event = ask(timeout=timeout)
        except TimeoutError:
            # The engine answers between commands: it is running a long one.
            raise APIError(
                503,
                f"the engine did not answer within {timeout:g} s; retry shortly",
                "engine_busy",
            ) from None
        except (
            engine_runtime.EngineUnhealthy,
            engine_runtime.ProtocolFatal,
            engine_runtime.RuntimeClosed,
        ) as error:
            raise self.refusal() or self._api_error(error) from None
        if event is None:
            return None
        snapshot = self._decode_status_event(event)
        self._cache_status(snapshot, restarts)
        return snapshot

    def submit(self, job):
        state = None

        def stop_matched():
            call = None
            with self.lock:
                call = state.call
            if call is not None:
                call.stop()

        def emit(text):
            job.events.put(("text", text))

        chat_format = job.chat_format
        streamer = CallbackStreamer(
            self.tokenizer,
            emit,
            job.stop_sequences,
            stop_matched,
            () if chat_format is None else chat_format.tags,
            None if chat_format is None else chat_format.header_tag,
            job.begun_header,
            chat_format.reasoning_header if job.reasoning_withheld else None,
        )
        state = _JobState(job, streamer)
        request = self._generation_request(job)
        self._admit(state, request)

    def _admit(self, state, request):
        """Write `state`'s `request` to the engine, with `state` in `active`.

        A new request and a re-run after an engine restart both come through
        here. A re-run forgets its failed call first, so the new call's
        completion is the one the finalizer takes. A refusal, a server
        closing or draining or a quarantined request, is the request's
        terminal; a re-run's is recorded too, as the request was admitted
        once, under its failed run's id (_refuse).
        """
        job = state.job
        with self.lock:
            if self.closing or self.draining:
                # A re-run is in `active`: detached, it leaves it.
                self._detach_locked(state)
                refusal = self._closed_error_locked()
            elif self.quarantine.refuses(request.fingerprint):
                # Retrying fails the same way until the quarantine ends.
                self._detach_locked(state)
                trace = self.runtime.last_crash_trace
                refusal = APIError(
                    400,
                    "this request was in flight at two engine failures in a "
                    "row; Splash refuses it for an hour after the second failure"
                    + (f" (crash trace: {trace})" if trace else ""),
                    "request_quarantined",
                )
            else:
                refusal = None
                state.terminal_enqueued = False
                state.started = False
                state.call = None
                self.active[job.request_id] = state
        if refusal is not None:
            self._refuse(state, refusal)
            return
        rerun = state.retried
        try:
            call = self.runtime.submit(
                request,
                # Bound to this run: a re-run's listener knows the failed
                # run's late events from its own.
                on_event=functools.partial(self._call_event, state, rerun),
                on_complete=functools.partial(self._call_completed, state),
            )
            with self.lock:
                # A failed run's submit that returns once its re-run was
                # admitted leaves the re-run's call alone: a stop or a cancel
                # goes to the run in flight. Until the re-run's submit
                # returns, the request is named by its failed run, as its
                # Started and Retry lines named it (_end_parked).
                current = rerun == state.retried
                if current or job.engine_request_id is None:
                    job.engine_request_id = call.request_id
                if current and not state.detached:
                    state.call = call
                cancel = state.detached or self.closing or job.cancelled.is_set()
            if cancel:
                call.cancel()
        except Exception as error:
            with self.lock:
                # One that raises then ends nothing: the re-run runs on.
                deliver = (
                    rerun == state.retried
                    and not state.detached
                    and not state.terminal_enqueued
                )
                if deliver:
                    self._detach_locked(state)
            if deliver:
                refusal = None
                if isinstance(
                    error,
                    (
                        engine_runtime.EngineUnhealthy,
                        engine_runtime.ProtocolFatal,
                        engine_runtime.RuntimeClosed,
                    ),
                ):
                    # Not admitted: refused as a request arriving now would be.
                    refusal = self.refusal()
                self._refuse(state, refusal or self._api_error(error))

    def _refuse(self, state, error):
        """Put a request's admission refusal. A re-run's ends the request as
        one dropped while it waits for its re-run ends (_end_parked)."""
        if state.retried:
            self._end_parked([state], error)
            return
        state.job.events.put(("error", error))

    def _call_event(self, state, rerun, call, event):
        """The runtime call's event listener, on the reader thread. `rerun`
        is whether the call is the request's re-run.

        A failure found off the reader thread (a status timeout) ends the
        call while the reader may still deliver the failed run's last events;
        once the request is parked, or its re-run admitted, they are dropped,
        so its client never sees the failed run's output. A run's first
        tokens begin its output under the same lock that parks it
        (_park_locked): a run is parked before its tokens, which are then
        dropped, or answered after them, never re-run once its client may
        have them. Its start and its prompt's progress are published under
        that lock too: a failed run's start published after its re-run's
        would put the failed run's cache in the request's usage. O(1) per
        event under the lock already taken: a flag compare, a dict lookup,
        type checks and a start's or a progress's publication, which never
        blocks."""
        with self.lock:
            if (
                state.detached
                or rerun != state.retried
                or state.job.request_id in self.parked
            ):
                return
            if isinstance(event, wire.TokensEvent):
                state.output_began = True
            if state.call is None:
                state.call = call
            cancel = state.job.cancelled.is_set() or self.closing
            # A start or a prompt's progress is published under the lock
            # that parks the run, so a failed run's never reaches its client
            # once the run is parked or its re-run admitted.
            published = isinstance(event, (wire.StartEvent, wire.PromptProgressEvent))
            if published:
                self._on_event(state, event)
        # A raise here is the call's callback error, which cancels it.
        if not published:
            self._on_event(state, event)
        if cancel:
            call.cancel()

    def _call_completed(self, state, call):
        """The runtime call's completion listener: queues the finalizer."""
        with self.lock:
            if state.detached or state.terminal_enqueued:
                return
            if state.call is None:
                state.call = call
            state.terminal_enqueued = True
            self.terminals.put((state, call))

    def _detach_locked(self, state):
        state.detach()
        if self.active.get(state.job.request_id) is state:
            del self.active[state.job.request_id]
            if not self.active:
                self.drained.notify_all()

    def _on_event(self, state, event):
        job = state.job
        if isinstance(event, wire.StartEvent):
            state.started = True
            cache = CacheInfo(
                "hit" if event.matched_prompt_tokens else "miss",
                event.matched_prompt_tokens,
                event.lane,
                prefix_tokens=event.prefix_tokens,
                state_source=_STATE_SOURCES[event.state_source],
                lost_state=event.lost_state,
                reuse_end=REUSE_ENDS[event.reuse_end],
                reuse_end_tokens=event.reuse_end_tokens,
            )
            with self.lock:
                job.cache = cache
            record = {
                "outcome": "started",
                "request_id": event.request_id,
                "prompt_tokens": len(job.prompt_tokens),
                "cached_tokens": cache.matched_tokens,
                "reuse_end": cache.reuse_end,
                "reuse_end_tokens": cache.reuse_end_tokens,
            }
            if job.reasoning is not None:
                record["reasoning"] = {
                    "sent_effort": job.reasoning.sent,
                    "effort": job.reasoning.effort,
                    "enable_thinking": job.reasoning.enable_thinking,
                    "template_effort": job.reasoning.template,
                    # Whether the generation prompt opened the reasoning, where
                    # the prompt decides it; None where the model opens its own
                    # (ChatFormat.prompt_switches_reasoning: Inkling 2's, Flint's).
                    "thinking": (
                        job.thinking
                        if job.chat_format.prompt_switches_reasoning
                        else None
                    ),
                }
            self._log(record)
            # A re-run starts again; its client has had its start.
            if not state.start_sent:
                state.start_sent = True
                job.events.put(("start", None))
        elif isinstance(event, wire.PromptProgressEvent):
            # A re-run's prefill starts over; its client's progress never
            # regresses.
            if state.retried and event.processed_tokens <= state.progress_forwarded:
                return
            state.progress_forwarded = event.processed_tokens
            job.events.put(
                (
                    "progress",
                    {
                        "total": len(job.prompt_tokens),
                        "cache": job.cache.matched_tokens,
                        "processed": event.processed_tokens,
                        "time_ms": event.elapsed_micros / 1000.0,
                    },
                )
            )
        elif isinstance(event, wire.TokensEvent):
            if job.latency is not None and event.tokens:
                job.latency.tokens()
            if event.sequence_offset == 0:
                state.first_token_batch_tokens = len(event.tokens)
            if job.constraint is not None:
                job.constraint.commit(event.tokens)
            state.streamer.put_tokens(event.tokens)

    def cancel(self, job, error=None):
        """Cancel job; with `error`, the failure that ends it, as the server
        ended it at its deadline, which its record names in place of a
        cancel: the request's one line says why it ended."""
        call = None
        with self.lock:
            if error is not None and not job.cancelled.is_set():
                job.ended_by = error
            job.cancelled.set()
            # A parked request is dropped: it has no call to cancel. It ends
            # with the failure that ended it, else as a cancelled run does.
            parked = self.parked.pop(job.request_id, None)
            if parked is not None:
                self._detach_locked(parked)
            elif (state := self.active.get(job.request_id)) is not None:
                call = state.call
        if parked is not None:
            self._end_parked([parked], error)
        if call is not None:
            call.cancel()

    def _finalize_loop(self):
        while True:
            item = self.terminals.get()
            if item is None:
                return
            state, call = item
            self._finalize(state, call)
            # Do not keep a finished request, its output and its events,
            # alive while waiting for the next one.
            del item, state, call

    def _finalize(self, state, call):
        job = state.job
        error = None
        result = None
        parked = False
        reruns, unfit = [], []
        try:
            done = call.result(0)
            if call.callback_error is not None:
                raise self._api_error(call.callback_error)
            if (
                job.constraint is not None
                and done.reason != wire.FinishReason.CANCELLED
                and state.streamer.stop_sequence is None
            ):
                # The grammar checks what was generated after the last mask. A
                # cancelled request, or one a stop sequence ended, needs no
                # check, and its last mask may still be computing.
                job.constraint.finish()
            state.streamer.end()
            job.reasoning_tokens = state.streamer.count_reasoning_tokens(
                job.chat_format, job.thinking, job.may_call_tools, job.answering
            )
            stop_sequence = state.streamer.stop_sequence
            job.thinking_open_at_length = (
                stop_sequence is None
                and done.reason == wire.FinishReason.LENGTH
                and state.streamer.reasoning_open(
                    job.chat_format, job.thinking, job.may_call_tools, job.answering
                )
            )
            result = NativeResult(
                reason=(
                    "stop"
                    if stop_sequence is not None
                    else self._FINISH_NAMES[done.reason]
                ),
                prompt_tokens=done.prompt_tokens,
                completion_tokens=(
                    len(state.streamer.token_ids)
                    if stop_sequence is not None
                    else done.completion_tokens
                ),
                option_logits=done.option_logits,
                log_normalizer=done.log_normalizer,
                top_token_ids=done.top_token_ids,
                top_logits=done.top_logits,
                start_to_first_token_ms=done.prefill_micros / 1000.0,
                first_token_to_done_ms=done.decode_micros / 1000.0,
                request_wall_ms=done.wall_micros / 1000.0,
                prefill_tokens=max(0, done.prompt_tokens - job.cache.matched_tokens),
                cache=replace(job.cache, deduplicated_tokens=done.deduplicated_tokens),
                stop_sequence=stop_sequence,
                first_token_batch_tokens=state.first_token_batch_tokens,
                drafted_tokens=done.drafted_tokens,
                accepted_draft_tokens=done.accepted_draft_tokens,
                draft_cycles=done.draft_cycles,
                bounded=done.bounded,
            )
            if job.latency is not None:
                latency = result.metrics["request_latency"]
                queued = latency.get("queue_to_start_ms")
                if queued is not None:
                    job.latency.metrics.observe("native_queue", queued / 1000.0)
        except (engine_runtime.EngineUnhealthy, engine_runtime.ProtocolFatal):
            # An admitted request ends with EngineUnhealthy or ProtocolFatal
            # only when the engine running it fails: it stopped or broke the
            # protocol. The listener has already decided whether that engine
            # restarts; the console names the failure. A request without
            # output yet waits for the restarted engine instead.
            with self.lock:
                parked = self.stop_reason is None and self._park_locked(state, call)
                if parked and job.engine_request_id is None:
                    # Failed before its start while its submit has not
                    # returned: the request is named by this run, as its
                    # Retry line names it, should its re-run never run
                    # (_end_parked).
                    job.engine_request_id = call.request_id
                if parked and self.restart_due is None:
                    # Parked once the relaunch its failure owed had taken the
                    # parked requests: re-run on that engine while it serves,
                    # as the relaunch would have; else by the relaunch the
                    # failure of that engine owes.
                    with self.runtime.serving_held() as serving:
                        if serving:
                            reruns, unfit = self._claim_parked_locked()
                if self.stop_reason is not None:
                    error = APIError(500, self.stop_reason, "engine_failed")
                elif not parked:
                    error = self._recovery_error_locked(admitted=True)
        except engine_runtime.RequestFailed as failure:
            # A request that does not fit even alone, as the engine says, is
            # answered as a prompt over the context; the console keeps the
            # engine's sentence (_record).
            error = (
                CapacityError(len(job.prompt_tokens), failure)
                if failure.capacity_limit
                else self._api_error(failure)
            )
        except Exception as unexpected:
            error = self._api_error(unexpected)
        finally:
            # A parked request stays active, its streamer carried into the
            # re-run.
            if not parked:
                with self.lock:
                    # A server whose engine stopped for good closes as it
                    # exits: that stop, not the close, ended these requests.
                    shutdown_requested = (
                        state.shutdown_requested and self.stop_reason is None
                    )
                    self._detach_locked(state)
        if parked:
            # The failed run's end, named by the engine's id its Started line
            # named; the re-run starts under an id of its own.
            self._log({"outcome": "retry", "request_id": call.request_id})
            self._rerun(reruns, unfit)
            return
        if result is not None and result.reason == "cancelled" and job.ended_by:
            result, error = None, job.ended_by
        if shutdown_requested:
            # Once close() has claimed an active HTTP request, its public
            # terminal is deterministic even if the native cancellation and
            # RuntimeClosed delivery race each other. A completion delivered
            # before close() acquires the state lock remains a normal result.
            result = None
            error = APIError(503, "server is shutting down", "server_shutdown")
        self._record(job, result=result, error=error, request_id=call.request_id)
        job.events.put(("error", error) if error else ("done", result))

    def _park_locked(self, state, call):
        """Park `state` for one re-run on the restarted engine, and say
        whether it was.

        Only while a relaunch is owed, so the relaunch that clears it takes
        the request, or once the engine the request was written to has been
        relaunched: that relaunch may have taken the parked requests before
        the finalizer came to this one, which _finalize then re-runs itself.
        A server closing or draining, a cancelled request, a re-run and one
        whose output began end instead.
        """
        # A restart can finish while the frame is being serialized. Only
        # the admitted call identifies its engine (generation 1 at start).
        generation = call.generation - 1
        if (
            self.closing
            or self.draining
            or (self.restart_due is None and self.runtime.restart_count == generation)
            or generation <= self.last_abandoned_generation
            or state.retried
            or state.output_began
            or state.job.cancelled.is_set()
        ):
            return False
        self.parked[state.job.request_id] = state
        return True

    @staticmethod
    def _api_error(error):
        if isinstance(error, APIError):
            return APIError(error.status, error.message, error.code)
        if isinstance(error, ConstraintError):
            return APIError(400, str(error), "constraint_error")
        if isinstance(error, engine_runtime.RequestFailed):
            code = error.code.decode("ascii", "replace")
            message = error.message_bytes.decode("utf-8", "replace")
            # The request's deadline, met in the engine, is worded as the
            # server words one it meets itself, a stream's among them: one
            # timeout, one message.
            if code == "deadline_exceeded":
                return APIError(504, "request timed out", "request_timeout")
            request_codes = {
                "invalid_constraint",
                "invalid_count",
                "invalid_deadline",
                "invalid_enum_value",
                "invalid_request",
                "invalid_sampling",
                "limit_exceeded",
            }
            status = 503 if error.retryable else 400 if code in request_codes else 500
            # The engine says when a retry may succeed where that is not at
            # once, as when the SSD cache's write budget refills.
            return APIError(status, message, code, error.retry_after_seconds or 1)
        if isinstance(error, engine_runtime.PixelsUnavailable):
            return NativeBackend._api_error(error.cause)
        if isinstance(error, engine_runtime.MaskComputationFailed):
            if error.retryable:
                return APIError(503, str(error), "runtime_busy")
            return APIError(400, str(error), "constraint_error")
        if isinstance(error, engine_runtime.PendingLimitExceeded):
            # The native pending limit is --queue-size, the HTTP request
            # gate's capacity, so only a race with the gate reaches it, as
            # when a cancelled request still holds its native slot: an
            # overload like the gate's own, retried the same way.
            return APIError(503, "request queue is full", "frontend_overloaded")
        if isinstance(
            error,
            (
                engine_runtime.EngineUnhealthy,
                engine_runtime.ProtocolFatal,
                engine_runtime.RuntimeClosed,
            ),
        ):
            return APIError(503, str(error), "runtime_unavailable")
        if isinstance(error, TimeoutError):
            return APIError(504, "request timed out", "request_timeout")
        return APIError(500, str(error), "runtime_error")

    def _record(self, job, result=None, error=None, request_id=None):
        record = {
            "outcome": result.reason if result else "error",
            "prompt_tokens": len(job.prompt_tokens),
        }
        if request_id is not None:
            record["request_id"] = request_id
        if result:
            record["completion_tokens"] = result.completion_tokens
            record["metrics"] = result.metrics
        if job.tools_signature:
            record["tools"] = {
                "count": job.tools_signature[0],
                "signature": job.tools_signature[1],
            }
        strict = bool(job.flags & wire.RequestFlag.STRICT_THINKING)
        open_at_length = result is not None and job.thinking_open_at_length
        if strict:
            record["strict_thinking"] = True
        if open_at_length:
            record["thinking_open_at_length"] = True
        with self.thinking_counts_lock:
            self.thinking_counts["requests"] += strict
            self.thinking_counts["thinking_open_at_length"] += open_at_length
        if error:
            record["error_code"] = error.code
            if isinstance(error, CapacityError):
                record["error_code"] = error.engine_code
                record["engine_reason"] = error.engine_reason
                record["remedy"] = error.remedy
            elif error.code in _ENGINE_RESOURCE_CODES:
                record["engine_reason"] = error.message
            error.logged = True
        self._log(record)

    def strict_thinking_stats(self):
        """What /status reports of strict thinking: the requests that ended
        with it, and those of every request the output limit ended inside
        their thinking (Job.thinking_open_at_length)."""
        with self.thinking_counts_lock:
            return dict(self.thinking_counts)

    def _log(self, record):
        # A request's start, when the engine admits it, and its end.
        try:
            self.request_logger(record)
        except Exception:
            pass

    def drain(self, seconds):
        """The first stop signal's drain: admits no request from now on (each
        gets the 503 server_shutdown a closing server answers with), ends at
        once those the engine has not started, with that error, and waits up
        to `seconds` for those it started to finish. Returns how many are
        still running; close() then ends them as it ends any."""
        error = APIError(503, "server is shutting down", "server_shutdown")
        deadline = time.monotonic() + seconds
        with self.lock:
            if self.closing or self.stop_reason is not None:
                return len(self.active)
            self.draining = True
            self.wakeup.set()
            # A parked request waits for its re-run, which no engine runs.
            waiting = [
                state
                for state in self.active.values()
                if not state.started or state.job.request_id in self.parked
            ]
        for state in waiting:
            self.cancel(state.job, error)
        with self.lock:
            while self.active and (remaining := deadline - time.monotonic()) > 0:
                self.drained.wait(remaining)
            return len(self.active)

    def close(self):
        with self.lock:
            if self.closing:
                return
            self.closing = True
            for state in self.active.values():
                state.shutdown_requested = True
            # Their failed calls are done; close's stranded pass skips them.
            parked = self._drain_parked_locked()
            parked_error = self._closed_error_locked()
        self._end_parked(parked, parked_error)
        # A word being told ends before close returns, and none follows it.
        with self.telling:
            pass
        self.wakeup.set()
        try:
            # Fails every call and a relaunch in progress, and stops the
            # engine, which takes no more work. A cancel per call first could
            # wait the write budget (write_progress) for a frame being written.
            self.runtime.close()
        finally:
            with self.lock:
                recovery = self.recovery
            if recovery is not None and recovery is not threading.current_thread():
                recovery.join(timeout=1.0)
            with self.lock:
                stranded = []
                for state in list(self.active.values()):
                    if state.terminal_enqueued:
                        continue
                    self._detach_locked(state)
                    stranded.append((state, self._closed_error_locked()))
            for state, error in stranded:
                # Named by its call's engine id, or, a re-run between its
                # failed run and its admission, by its failed run's, as a
                # refused re-run's line is (_end_parked).
                self._record(
                    state.job,
                    error=error,
                    request_id=(
                        state.call.request_id
                        if state.call
                        else state.job.engine_request_id
                    ),
                )
                state.job.events.put(("error", error))
            self.terminals.put(None)
            self.finalizer.join()
