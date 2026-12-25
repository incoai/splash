"""Prepare API requests for generation."""

import hashlib
import json
import secrets
import threading
from array import array
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from functools import cached_property, partial
from itertools import count
from pathlib import Path

from jinja2 import TemplateError

from . import images as image_input
from . import protocol as wire
from . import request_fields, scoring
from . import videos as video_input
from .backend import Job, ReasoningRequest
from .chat_format import REASONING_EFFORTS, named_effort
from .chat_messages import media_urls, normalize_messages, template_messages
from .chat_templates import (
    LATER_SYSTEM_UNSUPPORTED,
    NO_REASONING,
    RESERVED_TEMPLATE_KWARGS,
    TOOL_CALL_ID_NEEDED,
    render_chat_template,
    template_options,
)
from .diagnostics import print_status
from .documents import render_files
from .errors import (
    APIError,
    ContextLengthError,
    ImageCountError,
    RequestValidationError,
    field_error,
    remaining_request_time,
)
from .latency import LatencyMetrics
from .metrics import is_finite_number
from .output import MAX_STOP_CHARACTERS, REJECTED_CALL_REASONS, Counts
from .replies import OpenTurn
from .serve_options import STRICT_THINKING_MODES
from .tokenization import PromptTokenizer, tokenizable, unquoted
from .tool_schema import (
    ToolPolicy,
    declared_tools,
    json_grammar,
    normalize_response_format,
    normalize_tools,
    offers_calls,
    tool_grammar,
)

PREPARATION_WAIT_SECONDS = 30.0

# Lower nonzero temperatures are raised to this.
MIN_SAMPLING_TEMPERATURE = 0.01

# OpenAI's default for the endpoint.
COMPLETION_DEFAULT_MAX_TOKENS = 16


def _generation_prompt(probed, rendered, tokens, chat_format):
    """Whether the generation prompt opens the reasoning, and how many of the prompt's last tokens it is, zero if its
    tokens are not the prompt's last. `probed` holds the text and tokens found at startup, which must end the prompt."""
    text, ids = probed
    thinking = text.rfind(chat_format.think_open) > text.rfind(chat_format.think_close)
    if (
        not (text or chat_format.opens_own_message)
        or not rendered.endswith(text)
        or not (thinking or text.endswith(chat_format.prompt_opens))
    ):
        raise APIError(
            400, "chat template must end with an assistant generation prefix"
        )
    count = len(ids)
    return (
        thinking,
        count if count < len(tokens) and tuple(tokens[-count:]) == ids else 0,
    )


@dataclass(kw_only=True)
class Prompt:
    messages: list
    # Every tool the request offers, wherever its messages declare it.
    tools: list | None
    tool_policy: ToolPolicy | None
    # Those declared before any message other than a leading system message.
    head_tools: list | None
    reasoning_effort: str | None
    response_schema: dict | bool | None
    response_validator: object
    preserve_thinking: bool | None
    # The request's own setting, which outranks its reasoning effort; None if unset.
    enable_thinking: bool | None
    # Its other template variables, which outrank Splash's own.
    template_kwargs: dict
    # The effort the request sent, before the server's default or override.
    sent_effort: str | None
    # The effort set in chat_template_kwargs, which outranks the others; None if unset or the template reads none.
    template_effort: str | None
    response_format: dict | None

    @property
    def constrained(self):
        """Whether the request itself asks for a grammar."""
        return self.response_schema is not None or (
            self.tool_policy is not None and self.tool_policy.constrained
        )


class ReasoningOff(Enum):
    """How a request with reasoning off is served by a model that always opens its reasoning itself.
    Each value completes a line of the log."""

    # No call may start: the prompt opens the answer.
    ANSWER = "writes no reasoning, as no call may start"
    # A call may start and the thinking budget is 0: a grammar rules out reasoning.
    CALL_OR_ANSWER = "calls or answers without reasoning, as its budget is 0"
    # A call may start: the model reasons, and the client does not see it.
    UNSEEN = "reasons unseen at that effort, as a call may start"


def _declarations(messages):
    """Split tool declarations from the normalized messages: the messages without the leading ones, the tools those
    declare, and the later ones, which also keep their place among the messages."""
    start = next(
        index for index, message in enumerate(messages) if message["role"] != "system"
    )
    leading = [message["tools"] for message in messages[:start] if "tools" in message]
    later = [message for message in messages[start:] if "tools" in message]
    messages = [
        message
        for index, message in enumerate(messages)
        if index >= start or "tools" not in message
    ]
    return messages, leading, later


def _head_tokens(messages, tools, tokens, openings):
    """Where the system message and the tools end, which conversations share; the engine keeps a state there.
    Zero without them, or where a custom template opens its turns differently."""
    system = bool(messages) and messages[0].get("role") == "system"
    if not (system or tools):
        return 0
    end = len(tokens)
    for ids in openings:
        index = -1
        # index() scans in C, so the rest is compared only where the first token matches.
        while True:
            try:
                index = tokens.index(ids[0], index + 1, end)
            except ValueError:
                break
            if tuple(tokens[index : index + len(ids)]) == ids:
                end = index
                break
    return 0 if end >= len(tokens) else end


@dataclass(kw_only=True)
class RenderedPrompt:
    text: str
    tokens: array
    images: list
    image_urls: list[str]
    image_positions: list[int]
    thinking: bool
    # Counted before images are expanded, which leaves it unchanged as they come earlier.
    generation_prompt_tokens: int
    head_tokens: int
    videos: list
    video_urls: list[str]
    video_positions: list[int]
    # The generation prompt opened the model's answer.
    answering: bool
    # None without a generation prompt.
    turn: OpenTurn | None


@dataclass(frozen=True)
class GenerationOptions:
    """Sampling, stop and scheduling options shared by every generation API."""

    sampling: wire.SamplingParameters
    stop_sequences: tuple[str, ...]
    ignore_eos: bool
    seed: int
    priority: wire.RequestPriority
    cache_salt: int
    # None for no cap.
    thinking_token_budget: int | None


class Frontend:
    def __init__(
        self,
        tokenizer,
        backend,
        model,
        request_timeout,
        *,
        constraint_factory,
        chat_templates,
        chat_format,
        thinking_codec,
        response_store,
        max_image_pixels=image_input.MAX_PIXELS,
        image_format=image_input.QWEN_IMAGES,
        video_format=None,
        engine_binary=None,
        served_model_names=(),
        announce_served_name=False,
        reasoning_effort=None,
        default_reasoning_effort=None,
        default_thinking_token_budget=None,
        sampling_defaults=None,
        strict_thinking="off",
    ):
        # What the engine reported when it became ready. A relaunch may lower the context: read max_context for that.
        served = backend.runtime.capabilities
        preparation_capacity = served.max_concurrent_requests
        self.vision = served.vision
        self.latencies = LatencyMetrics()
        self.tokenizer = tokenizer
        # Requests choose among these, never the tokenizer's own.
        self.chat_templates = chat_templates
        self.chat_format = chat_format
        # Sized by the first engine's context, which every relaunch asks for again.
        self.prompt_tokenizer = PromptTokenizer(
            tokenizer,
            chat_format.message_boundary,
            served.max_context_tokens,
            served.max_concurrent_requests,
            quote_literals=chat_format.quote_literals,
            turn=(
                chat_format.turn_openings[1],
                chat_format.stop_tokens,
                chat_format.implied_closes,
                chat_format.call_syntax.call_tag,
                chat_format.call_syntax.value_open,
            ),
        )
        self.call_opening = wire.call_opening(
            self.prompt_tokenizer.turns.call_id,
            self.prompt_tokenizer.tokens(chat_format.call_mark),
        )
        # As tokens; a prompt's head ends at the first of them.
        self.turn_openings = tuple(
            tuple(tokenizer(text, add_special_tokens=False)["input_ids"])
            for text in chat_format.turn_openings
        )
        # /v1/score counters for /status; latency lives in status latency.
        self.score_lock = threading.Lock()
        self.score_stats = {
            "score_requests": 0,
            "score_prompt_tokens": 0,
            "score_cached_tokens": 0,
        }
        self.backend = backend
        # The loaded model, which /status reports even when clients use an alias.
        self.model = model
        names = tuple(served_model_names)
        if announce_served_name and not names:
            raise ValueError("announce_served_name needs a served model name")
        self.response_model = names[0] if announce_served_name else model
        # The reported name comes first, as clients configure themselves from the first entry of /v1/models.
        self.model_names = tuple(dict.fromkeys((self.response_model, model, *names)))
        # Overrides every request's own reasoning options; None leaves them alone.
        self.reasoning_effort = reasoning_effort
        if (
            default_reasoning_effort is not None
            and default_reasoning_effort not in REASONING_EFFORTS
        ):
            raise ValueError("invalid default_reasoning_effort")
        self.default_reasoning_effort = default_reasoning_effort
        if default_thinking_token_budget is not None and (
            not isinstance(default_thinking_token_budget, int)
            or isinstance(default_thinking_token_budget, bool)
            or default_thinking_token_budget < 0
        ):
            raise ValueError("invalid default_thinking_token_budget")
        self.default_thinking_token_budget = default_thinking_token_budget
        # Which requests may end their thinking only at its close, never at a stop token.
        if strict_thinking not in STRICT_THINKING_MODES:
            raise ValueError("invalid strict_thinking")
        self.strict_thinking = strict_thinking
        self.sampling_defaults = dict(sampling_defaults or {})
        for name, value in self.sampling_defaults.items():
            if request_fields.sampling_refusal(name, value) is not None:
                raise ValueError(f"invalid sampling default {name}={value!r}")
        self.request_timeout = request_timeout
        self.constraint_factory = constraint_factory
        self.images = image_input.ImageCache(image_format.prepare, max_image_pixels)
        # None where the model takes no video.
        if video_format is not None and chat_format.video_pad is None:
            raise ValueError("a format that takes video has a video placeholder")
        self.videos = (
            None
            if video_format is None
            else video_input.VideoCache(engine_binary, video_format)
        )
        self.ids = count(1)
        self.preparation_capacity = preparation_capacity
        self.preparation_slots = threading.BoundedSemaphore(preparation_capacity)
        self.preparation_lock = threading.Lock()
        self.preparation_active = 0
        self.preparation_waiting = 0
        # Efforts the chat template rejected, each with its alias, and the lines logged; under preparation_lock.
        self.effort_aliases = {}
        self.effort_lines = set()
        self.response_store = response_store
        self.thinking_codec = thinking_codec
        # Calls the model wrote that were not returned as calls.
        self.rejected_calls = Counts(REJECTED_CALL_REASONS)
        # Schema keywords that best-effort answers were generated without.
        self.unenforced_keywords = Counts()

    def accepts_model(self, model):
        """Whether a request may name `model`; none or an empty one means the served model."""
        return model in (None, "") or (
            isinstance(model, str) and model in self.model_names
        )

    def check_model(self, body):
        """Raise a 404 for a model the server does not answer to."""
        if not self.accepts_model(body.get("model")):
            raise APIError(404, f"model {body['model']} not found", "model_not_found")

    @property
    def max_context(self):
        """The latest engine's context; a relaunched engine may serve less than the first."""
        return self.backend.runtime.capabilities.max_context_tokens

    @property
    def input_modalities(self):
        if not self.vision:
            return ["text"]
        return ["text", "image", "pdf", *(["video"] if self.videos else [])]

    @property
    def reasoning_switch(self):
        return (
            self.chat_format.prompt_switches_reasoning and self.reasoning_effort is None
        )

    @property
    def reasoning(self):
        """What /v1/models reports of reasoning; no efforts where a request's effort would decide nothing."""
        if not self.chat_format.reasoning_switch or self.reasoning_effort is not None:
            return dict(NO_REASONING)
        template = self.chat_templates.select(None)
        reasoning = dict(template.reasoning)
        if (effort := self.default_reasoning_effort) is not None:
            reasoning["thinks"] = effort != "none"
            reasoning["default"] = template.effort_names.get(effort)
        return reasoning

    def status(self):
        status = self.backend.status()
        status["capabilities"] = {"max_context_tokens": self.max_context}
        status["vision"] = self.vision
        status["input_modalities"] = self.input_modalities
        status["reasoning_switch"] = self.reasoning_switch
        status["reasoning_effort"] = self.reasoning_effort
        status["chat_template"] = self.chat_templates.status()
        with self.preparation_lock:
            status["frontend"] = {
                "preparation_capacity": self.preparation_capacity,
                "active": self.preparation_active,
                "waiting": self.preparation_waiting,
            }
            status["reasoning_effort_aliases"] = dict(self.effort_aliases)
        status["grammar_cache"] = self.constraint_factory.stats()
        status["response_store"] = self.response_store.stats()
        status["tool_calls"] = {"rejected": self.rejected_calls.stats()}
        status["structured_output"] = {
            "keywords_not_enforced": self.unenforced_keywords.stats()
        }
        status["strict_thinking"] = {
            "mode": self.strict_thinking,
            **self.backend.thinking_counts.stats(),
        }
        status["image_cache"] = self.images.stats()
        status["tokenizer_cache"] = self.prompt_tokenizer.stats()
        with self.score_lock:
            status["score"] = dict(self.score_stats)
        status["latency"] = self.latencies.snapshot()
        return status

    def _prepare_images(self, messages, deadline, *, check_context=True):
        """Describe the images in the order the template renders them; their pixels are fetched later, on demand."""
        urls = media_urls(messages, "image_url")
        if len(urls) > wire.MAX_IMAGE_SPANS:
            raise ImageCountError()
        described = []
        tokens = 0
        for url in urls:
            # Decoding an image is slow, so check the deadline before each.
            remaining_request_time(deadline)
            try:
                image = self.images.describe(url)
            except image_input.ImageError as error:
                raise APIError(400, str(error)) from error
            tokens += image.tokens
            if check_context and tokens >= self.max_context:
                raise ContextLengthError(
                    tokens, self.max_context - 1, image_tokens_only=True
                )
            described.append(image)
        return described

    def _prepare_videos(
        self, messages, deadline, without_slot, images, *, check_context, decode=True
    ):
        """Prepare the videos in render order, decoding without the slot; without `decode`, only check the data URLs."""
        urls = media_urls(messages, "video_url")
        spans, tokens = len(images), sum(image.tokens for image in images)
        prepared = []
        for url in urls:
            remaining_request_time(deadline)
            try:
                payload, suffix = video_input.decode_data_url(url)
                if not decode:
                    continue
                video = self.videos.describe(payload, suffix, deadline, without_slot)
            except video_input.VideoError as error:
                raise APIError(400, str(error)) from error
            spans += len(video.groups)
            tokens += video.tokens
            if spans > wire.MAX_IMAGE_SPANS:
                raise APIError(
                    400,
                    f"requests support at most {wire.MAX_IMAGE_SPANS} images and "
                    "pairs of video frames",
                )
            if check_context and tokens >= self.max_context:
                raise ContextLengthError(
                    tokens, self.max_context - 1, image_tokens_only=True
                )
            prepared.append(video)
        return prepared

    def _image_pixels(self, urls, index):
        """An image's pixels, which the engine asks for; decoded again if the cache dropped them."""
        try:
            return self.images.prepare(urls[index]).pixels
        except image_input.ImageError as error:
            raise APIError(400, str(error)) from error

    def _image_tags(self):
        """The tokens before and after an image's placeholders; none where the template writes them itself."""
        ids = self.tokenizer.convert_tokens_to_ids
        tags = (self.chat_format.image_open, self.chat_format.image_close)
        return tuple([ids(tag)] if tag else [] for tag in tags)

    def _video_tokens(self, video):
        """The tokens a video's placeholder expands to, and where each frame group's tokens begin in them. The layout
        must match the model's own processor."""
        chat_format = self.chat_format
        ids = self.tokenizer.convert_tokens_to_ids
        pad, separator = ids(chat_format.video_pad), ids(chat_format.video_separator)
        tokens, starts = [ids(chat_format.video_open)], []
        for group, timestamp in zip(video.groups, video.timestamps, strict=True):
            if starts:
                tokens.append(separator)
            text = chat_format.video_timestamp.format(timestamp=timestamp)
            tokens += self._tokenize(text)
            starts.append(len(tokens))
            tokens += [pad] * group.tokens
        tokens.append(ids(chat_format.video_close))
        return tokens, starts

    def _image_token_count(self, prompt_tokens, prepared, widened=()):
        """The prompt's length once every placeholder is expanded; `widened` holds each video's tokens."""
        around = sum(map(len, self._image_tags()))
        return (
            len(prompt_tokens)
            + sum(image.tokens - 1 + around for image in prepared)
            + sum(len(tokens) - 1 for tokens in widened)
        )

    @staticmethod
    def _span(offset, image):
        """The span of an image or a video's frame group whose tokens begin at `offset`."""
        return wire.ImageSpan(
            offset,
            image.tokens,
            image.grid_height,
            image.grid_width,
            image.digest_lo,
            image.digest_hi,
            content_height=image.content_height,
            content_width=image.content_width,
            patch=image.patch,
            frames=image.frames,
            pool=image.pool,
        )

    def _expand_image_pads(
        self, prompt_tokens, prepared, positions, videos=(), video_positions=()
    ):
        """Expand every image and video placeholder. Returns the tokens, the spans in prompt order, and each span's
        source: (image,) or (video, group), by their indices in the request."""
        widened = [self._video_tokens(video) for video in videos]
        token_count = self._image_token_count(
            prompt_tokens, prepared, [tokens for tokens, _ in widened]
        )
        if token_count >= self.max_context:
            raise ContextLengthError(token_count, self.max_context - 1)
        expanded, spans, sources, cursor = array("I"), [], [], 0
        pad_id = self.tokenizer.convert_tokens_to_ids(self.chat_format.image_pad)
        opening, closing = self._image_tags()
        placeholders = sorted(
            [(position, index, None) for index, position in enumerate(positions)]
            + [
                (position, None, index)
                for index, position in enumerate(video_positions)
            ]
        )
        for position, image, video in placeholders:
            expanded.extend(prompt_tokens[cursor:position])
            if video is None:
                expanded.extend(opening)
                spans.append(self._span(len(expanded), prepared[image]))
                sources.append((image,))
                expanded.extend([pad_id] * prepared[image].tokens)
                expanded.extend(closing)
            else:
                tokens, starts = widened[video]
                for group, start in enumerate(starts):
                    spans.append(
                        self._span(len(expanded) + start, videos[video].groups[group])
                    )
                    sources.append((video, group))
                expanded.extend(tokens)
            cursor = position + 1
        expanded.extend(prompt_tokens[cursor:])
        return expanded, tuple(spans), tuple(sources)

    def _span_pixels(self, urls, videos, sources, span):
        source = sources[span]
        if len(source) == 1:
            return self._image_pixels(urls, source[0])
        try:
            return videos.pixels(*source)
        except video_input.VideoError as error:
            raise APIError(400, str(error)) from error

    def request_deadline(self, body, started_at):
        timeout = body.get("timeout")
        if timeout is None:
            timeout = self.request_timeout
        elif not is_finite_number(timeout) or timeout <= 0:
            raise RequestValidationError(
                [field_error(["timeout"], "timeout must be positive")]
            )
        return started_at + min(timeout, self.request_timeout)

    def prepare(
        self,
        body,
        *,
        deadline,
        flags=wire.RequestFlag(0),
        output_field=None,
        stop_field="stop",
    ):
        """Prepare a Chat request, or one converted to Chat, whose errors name its own output limit and stops."""
        with self.preparation(deadline) as without_slot:
            return self.chat_job(
                body,
                deadline=deadline,
                without_slot=without_slot,
                flags=flags,
                output_field=output_field,
                stop_field=stop_field,
            )

    def prepare_completion(self, body, *, deadline, flags=wire.RequestFlag(0)):
        """Prepare a text completion: the prompt is used as given, without template, reasoning, tools or images."""
        with self.preparation(deadline):
            self.check_model(body)
            for field in ("suffix", "logprobs"):
                if field in body:
                    raise APIError(400, f"{field} is not supported")
            if body.get("echo", False) is not False:
                raise APIError(400, "echo is not supported")
            for field in ("best_of", "n"):
                value = body.get(field, 1)
                if not isinstance(value, int) or isinstance(value, bool) or value != 1:
                    raise APIError(400, f"{field} must be 1")
            options = self._generation_options(body)
            if body.get("thinking_token_budget") not in (None, -1):
                raise APIError(
                    400, "thinking_token_budget is not supported for text completions"
                )
            prompt_tokens = self._completion_prompt(body.get("prompt"))
            remaining_request_time(deadline)
            requested = body.get("max_tokens")
            max_new = self._output_budget(
                COMPLETION_DEFAULT_MAX_TOKENS if requested is None else requested,
                prompt_tokens,
                "max_tokens",
            )
            return self._generation_job(
                options, prompt_tokens, max_new, deadline, flags
            )

    def _completion_prompt(self, prompt):
        """Encode a string with the tokenizer's own special tokens, or check token ids and use them as they are."""
        if isinstance(prompt, str):
            try:
                tokens = self._raw_tokens(prompt, add_special=True)
            except BaseException as error:
                raise APIError(400, "prompt could not be tokenized") from error
        elif isinstance(prompt, list) and all(type(token) is int for token in prompt):
            vocabulary = len(self.tokenizer)
            if any(not 0 <= token < vocabulary for token in prompt):
                raise APIError(400, "prompt token ids must be in the vocabulary")
            tokens = prompt
        else:
            raise APIError(400, "prompt must be one string or one array of token ids")
        if not tokens:
            raise APIError(400, "prompt must not be empty")
        return array("I", tokens)

    def count_tokens(self, body, *, deadline):
        with self.preparation(deadline) as without_slot:
            cache_salt = request_fields.cache_salt(body)
            prompt = self._prepare_prompt(
                body, None, deadline=deadline, without_slot=without_slot
            )
            rendered = self._render_prompt(
                prompt,
                deadline,
                cache_salt,
                check_context=False,
                without_slot=without_slot,
                reasoning_off=self._reasoning_off(prompt, body),
            )
            return self._image_token_count(
                rendered.tokens,
                rendered.images,
                [self._video_tokens(video)[0] for video in rendered.videos],
            )

    def tokenize(self, body, *, deadline):
        content = body.get("content")
        if not isinstance(content, str):
            raise APIError(400, "content must be a string")
        add_special = body.get("add_special", False)
        if not isinstance(add_special, bool):
            raise APIError(400, "add_special must be a boolean")
        for option, supported in (("parse_special", True), ("with_pieces", False)):
            if body.get(option, supported) is not supported:
                raise APIError(
                    400, f"only {option}={str(supported).lower()} is supported"
                )
        with self.preparation(deadline):
            try:
                tokens = self._raw_tokens(content, add_special=add_special)
            except BaseException as error:
                raise APIError(400, "content could not be tokenized") from error
            remaining_request_time(deadline)
            return tokens

    def score_job(self, prompt_tokens, slot_ids, deadline, priority, cache_salt):
        """A job that reads the logits of `slot_ids` at the prompt's end and generates nothing."""
        return Job(
            request_id=next(self.ids),
            prompt_tokens=prompt_tokens,
            max_new_tokens=0,
            seed=0,
            sampling=wire.SamplingParameters(),
            deadline=deadline,
            priority=priority,
            score_tokens=tuple(slot_ids),
            public_id=secrets.token_hex(16),
            cache_salt=cache_salt,
        )

    def record_score(self, prompt_tokens, cached_tokens, seconds):
        """Count one completed /v1/score request and its latency."""
        with self.score_lock:
            self.score_stats["score_requests"] += 1
            self.score_stats["score_prompt_tokens"] += prompt_tokens
            self.score_stats["score_cached_tokens"] += cached_tokens
        self.latencies.observe("score_request", seconds)

    def prepare_score(self, body, *, deadline, index=None):
        """A /v1/score request: its messages rendered exactly as Chat renders
        them, the assistant prefix after the generation prompt, and its
        labels' single tokens in that position (scoring.py). A model that
        opens its reasoning itself (chat_format.think_start_ids), which a
        request's effort leaves reasoning, would open it where the generation
        prompt ends: there an empty think block in its format's own marks
        (think_open, think_close) comes first, after which it answers, unless
        the prefix opens the think block itself. Without labels and
        label_token_ids it is a read, which resolves no label tokens; a read
        without a prefix takes the prompt as Chat would send it, a think block
        it opens included, so an agent's reasoning request can be warmed."""
        try:
            options = scoring.validate_options(body, index=index)
        except scoring.ScoreRequestError as error:
            raise APIError(400, str(error)) from error
        priority = request_fields.priority(body)
        cache_salt = request_fields.cache_salt(body)
        with self.preparation(deadline) as without_slot:
            prompt = self._prepare_prompt(
                body, None, deadline=deadline, without_slot=without_slot
            )
            if media_urls(prompt.messages, "video_url"):
                raise APIError(400, "video input is not supported in score requests")
            rendered = self._render_prompt(prompt, deadline, cache_salt)
            read = options.labels is None and options.label_token_ids is None
            prefix = options.assistant_prefix
            if rendered.thinking and not (read and not prefix):
                raise APIError(
                    400,
                    "scoring reads the answer after the reasoning block; the "
                    "rendered prompt opens a think block, so set "
                    '"reasoning_effort": "none"',
                )
            chat_format = self.chat_format
            if (
                not rendered.thinking
                and chat_format.think_start_ids
                and not prefix.startswith(chat_format.think_open)
            ):
                prefix = chat_format.think_open + chat_format.think_close + prefix
            text = rendered.text + prefix
            ids = list(rendered.tokens)
            if prefix:
                with self.latencies.measure("tokenization"):
                    extended = list(self.prompt_tokenizer.encode(text, cache_salt))
                if extended[: len(ids)] != ids or len(extended) == len(ids):
                    raise APIError(
                        400,
                        "assistant_prefix changes the tokenization of the prompt "
                        "before it or adds no token",
                    )
                ids = extended
            prefix_tokens = len(ids) - len(rendered.tokens)
            remaining_request_time(deadline)
            if read:
                # A read resolves no label tokens: its job carries no score
                # tokens and no answer metadata, and only warms the prompt.
                token_ids = ()
                score_meta = None
            else:
                try:
                    with self.latencies.measure("tokenization"):
                        labels, token_ids = scoring.resolve_labels(
                            self.tokenizer,
                            lambda text: self.prompt_tokenizer.encode(text, cache_salt),
                            text,
                            ids,
                            options,
                            len(self.tokenizer),
                        )
                except scoring.ScoreRequestError as error:
                    raise APIError(400, str(error), details=error.details) from error
                score_meta = {"labels": labels, "options": options}
            image_spans = ()
            if rendered.images:
                ids, image_spans, _ = self._expand_image_pads(
                    ids, rendered.images, rendered.image_positions
                )
            if len(ids) > self.max_context:
                raise ContextLengthError(len(ids), self.max_context)
            remaining_request_time(deadline)
            job = Job(
                request_id=next(self.ids),
                prompt_tokens=array("I", ids),
                max_new_tokens=0,
                seed=0,
                sampling=wire.SamplingParameters(),
                deadline=deadline,
                priority=priority,
                score_tokens=tuple(token_ids),
                image_spans=image_spans,
                # As for Chat: the engine asks for the pixels of the images it
                # encodes (_image_pixels), so the frame carries none.
                pixel_provider=(
                    partial(self._image_pixels, rendered.image_urls)
                    if image_spans
                    else None
                ),
                image_source_bytes=sum(map(len, rendered.image_urls)),
                # Reusable state stays before the assistant turn, as for Chat.
                generation_prompt_tokens=(
                    rendered.generation_prompt_tokens + prefix_tokens
                    if rendered.generation_prompt_tokens
                    else 0
                ),
                public_id=secrets.token_hex(16),
                score_meta=score_meta,
                cache_salt=cache_salt,
            )
        return job

    def apply_template(self, body, *, deadline):
        add_generation_prompt = body.get("add_generation_prompt", True)
        if not isinstance(add_generation_prompt, bool):
            raise APIError(400, "add_generation_prompt must be a boolean")
        with self.preparation(deadline) as without_slot:
            cache_salt = request_fields.cache_salt(body)
            prompt = self._prepare_prompt(
                body, None, deadline=deadline, without_slot=without_slot
            )
            return self._render_prompt(
                prompt,
                deadline,
                cache_salt,
                check_context=False,
                add_generation_prompt=add_generation_prompt,
                without_slot=without_slot,
                reasoning_off=self._reasoning_off(prompt, body),
                decode_videos=False,
            ).text

    @contextmanager
    def preparation(self, deadline):
        """Hold a preparation slot; the context manager yielded gives it up for work on a PDF or video worker."""
        self._take_preparation_slot(deadline)
        held = True

        @contextmanager
        def without_slot():
            nonlocal held
            self._give_preparation_slot()
            held = False
            yield
            self._take_preparation_slot(deadline)
            held = True

        try:
            remaining_request_time(deadline)
            with self.latencies.measure("preparation"):
                yield without_slot
        finally:
            if held:
                self._give_preparation_slot()

    def _take_preparation_slot(self, deadline):
        remaining = remaining_request_time(deadline)
        with self.preparation_lock:
            self.preparation_waiting += 1
        with self.latencies.measure("preparation_queue"):
            acquired = self.preparation_slots.acquire(
                timeout=min(remaining, PREPARATION_WAIT_SECONDS)
            )
        with self.preparation_lock:
            self.preparation_waiting -= 1
            if acquired:
                self.preparation_active += 1
        if not acquired:
            remaining_request_time(deadline)
            raise APIError(
                503,
                "frontend preparation capacity is exhausted",
                "frontend_overloaded",
            )

    def _give_preparation_slot(self):
        with self.preparation_lock:
            self.preparation_active -= 1
        self.preparation_slots.release()

    def _prepare_prompt(self, body, responses_tools, *, deadline, without_slot):
        self.check_model(body)
        sent_effort = body.get("reasoning_effort")
        if sent_effort is not None:
            sent_effort = named_effort(sent_effort)
            if sent_effort is None:
                raise APIError(400, "invalid reasoning_effort")
        reasoning_effort = sent_effort
        if reasoning_effort is None:
            reasoning_effort = self.default_reasoning_effort
        preserve_thinking = body.get("preserve_thinking")
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise APIError(400, "preserve_thinking must be a boolean")
        template_kwargs = body.get("chat_template_kwargs")
        if template_kwargs is None:
            template_kwargs = {}
        elif not isinstance(template_kwargs, dict):
            raise APIError(400, "chat_template_kwargs must be an object")
        elif reserved := sorted(RESERVED_TEMPLATE_KWARGS & template_kwargs.keys()):
            raise APIError(400, f"chat_template_kwargs cannot set {reserved[0]}")
        template_kwargs = dict(template_kwargs)
        enable_thinking = template_kwargs.pop("enable_thinking", None)
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise APIError(
                400, "chat_template_kwargs enable_thinking must be a boolean"
            )
        # Some clients send enable_thinking at the top level; both places mean the same.
        top_level = body.get("enable_thinking")
        if top_level is not None:
            if not isinstance(top_level, bool):
                raise APIError(400, "enable_thinking must be a boolean")
            if enable_thinking not in (None, top_level):
                raise APIError(
                    400,
                    "enable_thinking and chat_template_kwargs enable_thinking differ",
                )
            enable_thinking = top_level
        if self.reasoning_effort is not None:
            # The server's effort replaces everything the request says of reasoning, but only after the checks above, so
            # that a malformed field is still refused.
            reasoning_effort, enable_thinking = self.reasoning_effort, None
            template_kwargs.pop("reasoning_effort", None)
        template_effort = template_kwargs.get("reasoning_effort")
        messages, leading, later = _declarations(
            normalize_messages(
                body.get("messages"),
                vision=self.vision,
                frames_text_parts=self.chat_templates.frames_text_parts,
                video=self.videos is not None,
            )
        )
        # All declarations share one name space; a later tool replaces an earlier one of the same name.
        lists, tool_policy = normalize_tools(
            body.get("tools"),
            body.get("tool_choice"),
            body.get("parallel_tool_calls", True),
            responses_tools,
            declarations=[*leading, *(message["tools"] for message in later)],
        )
        # A call that opens like one of the format's own frames would never be read as a call.
        for name in sorted(tool_policy.names if tool_policy is not None else ()):
            if self.chat_format.call_is_frame(name):
                raise APIError(
                    400,
                    f"tool {name} cannot be called by this model: a message that "
                    "opens as its call is the model's own reasoning or text",
                )
        # The lists come back in order: the top-level one, the leading declarations', then each later one's.
        head = lists[: 1 + len(leading)]
        for message, listed in zip(later, lists[len(head) :], strict=True):
            message["tools"] = listed
        tools = declared_tools(lists)
        # The server's default stands aside for an effort the request's template kwargs name.
        if (
            sent_effort is None
            and self.default_reasoning_effort is not None
            and self.chat_templates.select(tools).reads_effort
            and (named := named_effort(template_effort)) is not None
        ):
            reasoning_effort = named
        if self.chat_templates.select(tools).needs_tool_call_id:
            # The template would raise without naming the message.
            for index, message in enumerate(body["messages"]):
                if message["role"] == "tool" and not message.get("tool_call_id"):
                    raise APIError(
                        400,
                        f"messages[{index}] is a tool message without a "
                        f"tool_call_id: {TOOL_CALL_ID_NEEDED}",
                    )
        response_schema, response_validator = normalize_response_format(
            body.get("response_format")
        )
        # Render PDFs only after every check: a render can hold the only PDF worker for a long time.
        messages = template_messages(
            render_files(messages, deadline=deadline, without_slot=without_slot)
        )
        return Prompt(
            messages=messages,
            tools=tools,
            tool_policy=tool_policy,
            head_tools=declared_tools(head),
            reasoning_effort=reasoning_effort,
            response_schema=response_schema,
            response_validator=response_validator,
            preserve_thinking=preserve_thinking,
            enable_thinking=enable_thinking,
            template_kwargs=template_kwargs,
            sent_effort=sent_effort,
            template_effort=template_effort
            if template_effort in REASONING_EFFORTS
            and self.chat_templates.select(tools).reads_effort
            else None,
            response_format=body.get("response_format")
            if response_schema is not None
            else None,
        )

    def _tokenize(self, text, *, add_special_tokens=False):
        with self.latencies.measure("tokenization"):
            return self.prompt_tokenizer.raw_ids(
                tokenizable(text), add_special_tokens=add_special_tokens
            )

    @cached_property
    def _adds_bos(self):
        """Whether the tokenizer puts its BOS before a text it encodes with special tokens."""
        bos = self.tokenizer.bos_token_id
        return self.tokenizer("a", add_special_tokens=True)["input_ids"][:1] == [bos]

    def _raw_tokens(self, text, *, add_special):
        """The tokens of a text a client sent as it is. If the text spells its own BOS, the one the tokenizer adds is
        dropped, as the model was trained on a single one."""
        tokens = self._tokenize(text, add_special_tokens=add_special)
        if add_special:
            bos = self.tokenizer.bos_token_id
            if bos is not None and tokens[:2] == [bos, bos] and self._adds_bos:
                return tokens[1:]
        return tokens

    def _apply_chat_template(self, messages, source, options):
        """Render the prompt, the request's text quoted, and return the alias rendered for a rejected effort."""
        with self.latencies.measure("template"):
            quote = self.prompt_tokenizer.quote
            return render_chat_template(
                self.tokenizer,
                quote(messages),
                {
                    "tokenize": False,
                    "return_dict": False,
                    "chat_template": source,
                    **{name: quote(value) for name, value in options.items()},
                },
            )

    def _report_effort_alias(self, effort, alias, reasoning_off=None):
        """Log once that the template rejects `effort` and what is rendered instead."""
        line = (
            f"Reasoning effort · {effort} is served as {alias}: "
            f"the chat template of {self.model} rejects {effort}"
            if reasoning_off is None
            else f"Reasoning effort · {effort} renders as {alias}, as the chat "
            f"template of {self.model} rejects {effort}: a request at {effort} "
            f"{reasoning_off.value}"
        )
        with self.preparation_lock:
            self.effort_aliases.setdefault(effort, alias)
            if line in self.effort_lines:
                return
            self.effort_lines.add(line)
        print_status(line)

    def _render_prompt(
        self,
        prompt,
        deadline,
        cache_salt,
        *,
        check_context=True,
        add_generation_prompt=True,
        without_slot=nullcontext,
        reasoning_off=None,
        decode_videos=True,
    ):
        """Render and tokenize the prompt and prepare its images and videos."""
        chat_template = self.chat_templates.select(prompt.tools)
        messages, tools, source = prompt.messages, prompt.tools, chat_template.source
        # The template need not accept later declarations as system messages.
        without_declarations = [
            message for message in messages if "tools" not in message
        ]
        if not chat_template.accepts(without_declarations):
            raise APIError(400, LATER_SYSTEM_UNSUPPORTED)
        if len(without_declarations) < len(messages):
            # Declare the later tools in place if the template can, which keeps the tokens before them, else at the top.
            if chat_template.declaring_source is None:
                messages = without_declarations
            else:
                tools = prompt.head_tools
                source = chat_template.declaring_source
        options = template_options(
            reasoning_effort=prompt.reasoning_effort,
            preserve_thinking=prompt.preserve_thinking,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=prompt.enable_thinking,
        )
        if prompt.response_format is not None and chat_template.reads_response_format:
            options["response_format"] = prompt.response_format
        options |= prompt.template_kwargs
        with self.latencies.measure("images"):
            images = self._prepare_images(
                messages, deadline, check_context=check_context
            )
            videos = self._prepare_videos(
                messages,
                deadline,
                without_slot,
                images,
                check_context=check_context,
                decode=decode_videos,
            )
        remaining_request_time(deadline)
        try:
            rendered, alias = self._apply_chat_template(messages, source, options)
            with self.latencies.measure("tokenization"):
                tokens = self.prompt_tokenizer.encode(rendered, cache_salt)
        except APIError:
            raise
        except BaseException as error:
            frame = error.__traceback__
            template_frame = None
            while True:
                if frame.tb_frame.f_code.co_filename == "<template>":
                    template_frame = frame
                if frame.tb_next is None:
                    break
                frame = frame.tb_next
            frame = template_frame or frame
            location = Path(frame.tb_frame.f_code.co_filename).name
            print_status(
                f"Template error · {type(error).__name__} · {location}:{frame.tb_lineno}",
                error=True,
            )
            # A template's own refusal is safe to show; other errors may expose internals. Log neither.
            reason = (
                f": {unquoted(str(error))}" if isinstance(error, TemplateError) else ""
            )
            raise APIError(400, f"messages could not be rendered{reason}") from error
        if alias is not None:
            effort = options["reasoning_effort"]
            self._report_effort_alias(
                effort, alias, reasoning_off if effort == "none" else None
            )
        marked, rendered = rendered, unquoted(rendered)
        # Client text never encodes as an added token, so each pad here is one the template wrote.
        positions = []
        if images:
            pad_id = self.tokenizer.convert_tokens_to_ids(self.chat_format.image_pad)
            positions = [index for index, token in enumerate(tokens) if token == pad_id]
            if len(positions) != len(images):
                raise APIError(400, "image count does not match the rendered template")
        # Without decode_videos there are URLs but no prepared videos.
        video_urls = media_urls(messages, "video_url")
        video_positions = []
        if video_urls:
            pad_id = self.tokenizer.convert_tokens_to_ids(self.chat_format.video_pad)
            video_positions = [
                index for index, token in enumerate(tokens) if token == pad_id
            ]
            if len(video_positions) != len(video_urls):
                raise APIError(400, "video count does not match the rendered template")
        remaining_request_time(deadline)
        thinking, generation_prompt_tokens = False, 0
        if add_generation_prompt:
            thinking, generation_prompt_tokens = _generation_prompt(
                chat_template.generation_prompt(options),
                rendered,
                tokens,
                self.chat_format,
            )
        head_tokens = _head_tokens(messages, tools, tokens, self.turn_openings)
        answering = (
            add_generation_prompt
            and not thinking
            and reasoning_off is ReasoningOff.ANSWER
            and not prompt.constrained
        )
        if answering:
            # Continue the generation prompt with the answer's opening, so that the model writes no reasoning first.
            opening = self.chat_format.answer_opening
            rendered += opening
            added = self._tokenize(opening)
            tokens.extend(added)
            if generation_prompt_tokens:
                generation_prompt_tokens += len(added)
        turn = (
            self.prompt_tokenizer.open_turn(marked, tokens, cache_salt)
            if add_generation_prompt
            else None
        )
        return RenderedPrompt(
            text=rendered,
            tokens=tokens,
            images=images,
            image_urls=media_urls(messages, "image_url"),
            image_positions=positions,
            thinking=thinking,
            generation_prompt_tokens=generation_prompt_tokens,
            head_tokens=head_tokens,
            videos=videos,
            # Must match `videos`, which is empty without decode_videos.
            video_urls=video_urls if decode_videos else [],
            video_positions=video_positions if decode_videos else [],
            answering=answering,
            turn=turn,
        )

    def _reasoning_off(self, prompt, body):
        """How a request that turns reasoning off is served when the model opens its reasoning itself.
        None when it is left on or the prompt itself can switch it."""
        if not self.chat_format.answer_opening:
            return None
        thinking_token_budget = self._thinking_token_budget(body)
        options = (
            template_options(
                reasoning_effort=prompt.reasoning_effort,
                preserve_thinking=None,
                tools=None,
                add_generation_prompt=False,
                enable_thinking=prompt.enable_thinking,
            )
            | prompt.template_kwargs
        )
        if not (
            thinking_token_budget == 0
            or options.get("enable_thinking") is False
            or options.get("reasoning_effort") == "none"
        ):
            return None
        if not offers_calls(prompt.tool_policy):
            return ReasoningOff.ANSWER
        if thinking_token_budget == 0:
            return ReasoningOff.CALL_OR_ANSWER
        return ReasoningOff.UNSEEN

    def chat_job(
        self,
        body,
        *,
        deadline,
        without_slot,
        flags=wire.RequestFlag(0),
        output_field=None,
        stop_field="stop",
        responses_tools=None,
    ):
        """The generation job of a Chat body, prepared under the caller's preparation slot."""
        # Check cheap fields before the prompt, which may render documents.
        options = self._generation_options(body, stop_field)
        n = body.get("n", 1)
        logprobs = body.get("logprobs")
        if (
            not isinstance(n, int)
            or isinstance(n, bool)
            or n != 1
            or (logprobs is not None and (not isinstance(logprobs, bool) or logprobs))
            or body.get("top_logprobs") is not None
        ):
            raise APIError(
                400, "n, logprobs and top_logprobs are not currently supported"
            )
        prompt = self._prepare_prompt(
            body, responses_tools, deadline=deadline, without_slot=without_slot
        )
        tools, tool_policy = prompt.tools, prompt.tool_policy
        response_schema, response_validator = (
            prompt.response_schema,
            prompt.response_validator,
        )
        # `implied`: a grammar the request did not ask for, which turns its reasoning off.
        reasoning_off = self._reasoning_off(prompt, body)
        implied = reasoning_off is ReasoningOff.CALL_OR_ANSWER
        constrained = prompt.constrained or implied
        tool_constrained = tool_policy is not None and constrained
        reasoning = reasoning_off in (None, ReasoningOff.UNSEEN)
        if options.ignore_eos and constrained:
            raise APIError(
                400,
                "ignore_eos cannot be combined with a thinking budget of 0 "
                "beside tools a call may use, whose turn a grammar holds"
                if implied and not prompt.constrained
                else "ignore_eos cannot be combined with constrained tool calls, "
                "tool_choice none or structured output",
            )
        rendered = self._render_prompt(
            prompt,
            deadline,
            options.cache_salt,
            without_slot=without_slot,
            reasoning_off=reasoning_off,
        )
        prompt_tokens, prepared_images = rendered.tokens, rendered.images
        image_positions, thinking = rendered.image_positions, rendered.thinking
        constraint = None
        remaining_request_time(deadline)
        if constrained:
            with self.latencies.measure("grammar"):
                if tool_constrained:
                    constraint = self.constraint_factory.create(
                        tool_grammar(
                            tool_policy,
                            thinking,
                            response_schema,
                            chat_format=self.chat_format,
                            reasoning=reasoning,
                        ),
                        timeout=remaining_request_time(deadline),
                        prefixes=lambda: self._call_openings(tool_policy, thinking),
                    )
                else:
                    constraint = self.constraint_factory.create(
                        json_grammar(
                            response_schema,
                            thinking,
                            chat_format=self.chat_format,
                            reasoning=reasoning,
                        ),
                        timeout=remaining_request_time(deadline),
                    )
            # The grammar covers whole messages, but the prompt wrote the start of the first.
            begun = "" if thinking else self.chat_format.prompt_opens
            if constraint is not None and begun:
                constraint.commit(self._tokenize(begun))
        remaining_request_time(deadline)
        tools_signature = None
        if tools:
            digest = hashlib.sha1(
                json.dumps(tools, separators=(",", ":")).encode()
            ).hexdigest()[:8]
            tools_signature = (len(tools), digest)
        image_spans = sources = ()
        if prepared_images or rendered.videos:
            prompt_tokens, image_spans, sources = self._expand_image_pads(
                prompt_tokens,
                prepared_images,
                image_positions,
                rendered.videos,
                rendered.video_positions,
            )
        remaining_request_time(deadline)
        requested = body.get("max_completion_tokens", body.get("max_tokens"))
        if output_field is None:
            # Errors name the field the client sent.
            output_field = (
                "max_completion_tokens"
                if "max_completion_tokens" in body
                else "max_tokens"
            )
        max_new = self._output_budget(requested, prompt_tokens, output_field)
        # A grammar decides itself when thinking ends, and ignore_eos has no stop token to hold back.
        if (
            thinking
            and constraint is None
            and not options.ignore_eos
            and (
                self.strict_thinking == "on"
                or (self.strict_thinking == "auto" and offers_calls(tool_policy))
            )
        ):
            flags |= wire.RequestFlag.STRICT_THINKING
        return self._generation_job(
            options,
            prompt_tokens,
            max_new,
            deadline,
            flags,
            thinking=thinking,
            answering=rendered.answering,
            reasoning_withheld=reasoning_off is not None,
            reasoning=ReasoningRequest(
                prompt.sent_effort,
                prompt.reasoning_effort,
                prompt.enable_thinking,
                prompt.template_effort,
            ),
            chat_format=self.chat_format,
            # Dropped where the prompt has no reasoning to cap.
            thinking_token_budget=(
                options.thinking_token_budget
                if thinking or self.chat_format.budget_start_ids
                else None
            ),
            tool_policy=tool_policy,
            response_validator=response_validator,
            response_format=body.get("response_format"),
            constraint=constraint,
            image_spans=image_spans,
            # Do not bind this to a local: a template error can keep this frame alive, and with it the image sources.
            pixel_provider=(
                partial(
                    self._span_pixels,
                    rendered.image_urls,
                    video_input.RequestVideos(
                        self.videos, rendered.video_urls, rendered.videos, deadline
                    ),
                    sources,
                )
                if image_spans
                else None
            ),
            image_source_bytes=sum(map(len, rendered.image_urls + rendered.video_urls)),
            tools_signature=tools_signature,
            keep_reply=(
                partial(self.prompt_tokenizer.turns.keep, rendered.turn)
                if rendered.turn is not None
                else None
            ),
            generation_prompt_tokens=rendered.generation_prompt_tokens,
            head_tokens=rendered.head_tokens,
            call_opening=self.call_opening
            if offers_calls(tool_policy)
            else wire.call_opening(),
            requested_max_new_tokens=requested,
        )

    def _call_openings(self, policy, thinking):
        """For each strict tool, the tokens that begin its call, and the error if the parser refuses its parameters."""
        chat_format = self.chat_format
        reasoning = [chat_format.think_end_id] if thinking else []
        return [
            (
                reasoning
                + self._tokenize(
                    chat_format.call_syntax.call_tag
                    + chat_format.call_syntax.function_opening(name),
                ),
                f"tool {name} has too many parameters to constrain",
            )
            for name in policy.schemas
            if name in policy.strict
        ]

    def _generation_options(self, body, stop_field="stop"):
        numbers = {}
        for name, (default, _, _) in request_fields.SAMPLING_NUMBERS.items():
            value = body.get(name, self.sampling_defaults.get(name, default))
            if (refusal := request_fields.sampling_refusal(name, value)) is not None:
                raise APIError(400, refusal)
            numbers[name] = float(value)
        if 0 < numbers["temperature"] < MIN_SAMPLING_TEMPERATURE:
            numbers["temperature"] = MIN_SAMPLING_TEMPERATURE
        # The engine takes 0 for "every token"; larger values than its u32 holds mean the same.
        top_k = body.get("top_k", self.sampling_defaults.get("top_k", 0))
        if (refusal := request_fields.sampling_refusal("top_k", top_k)) is not None:
            raise APIError(400, refusal)
        top_k = min(max(top_k, 0), 0xFFFFFFFF)
        stop = body.get("stop")
        if stop is None:
            stop_sequences = ()
        elif isinstance(stop, str) and stop:
            stop_sequences = (stop,)
        elif isinstance(stop, list) and all(
            isinstance(value, str) and value for value in stop
        ):
            stop_sequences = tuple(stop)
        else:
            raise APIError(400, "stop must be a string or up to four strings")
        if len(stop_sequences) > 4:
            raise APIError(400, f"{stop_field} must be up to four strings")
        if any(len(value) > MAX_STOP_CHARACTERS for value in stop_sequences):
            raise APIError(
                400,
                f"each of {stop_field} must be at most {MAX_STOP_CHARACTERS} "
                "characters",
            )
        # Refuse logit_bias rather than ignore it.
        if body.get("logit_bias") not in (None, {}):
            raise APIError(400, "logit_bias is not supported")
        ignore_eos = body.get("ignore_eos", False)
        if not isinstance(ignore_eos, bool):
            raise APIError(400, "ignore_eos must be a boolean")
        seed = body.get("seed", -1)
        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
            or not -(2**63) <= seed < 2**64
        ):
            raise APIError(400, "seed must be a 64-bit integer")
        # -1 asks for a random seed; other negative ones are taken as their 64 bits.
        seed = secrets.randbits(64) if seed == -1 else seed % 2**64
        return GenerationOptions(
            wire.SamplingParameters(top_k=top_k, **numbers),
            stop_sequences,
            ignore_eos,
            seed,
            request_fields.priority(body),
            request_fields.cache_salt(body),
            self._thinking_token_budget(body),
        )

    def _thinking_token_budget(self, body):
        """The request's thinking budget, else the server's; None (sent as -1) for no cap."""
        budget = body.get("thinking_token_budget")
        if budget is None:
            return self.default_thinking_token_budget
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < -1:
            raise APIError(
                400,
                "thinking_token_budget must be a non-negative integer or -1 for no cap",
            )
        return None if budget == -1 else budget

    def _output_budget(self, requested, prompt_tokens, field):
        """The output limit, lowered to what the prompt leaves of the context; `field` names it in errors."""
        if len(prompt_tokens) >= self.max_context:
            raise ContextLengthError(len(prompt_tokens), self.max_context - 1)
        remaining = self.max_context - len(prompt_tokens)
        max_new = remaining if requested is None else requested
        if not isinstance(max_new, int) or isinstance(max_new, bool) or max_new <= 0:
            raise APIError(400, f"{field} must be a positive integer")
        return min(max_new, remaining)

    def _generation_job(
        self, options, prompt_tokens, max_new, deadline, flags, **fields
    ):
        if options.ignore_eos:
            flags |= wire.RequestFlag.IGNORE_END_OF_SEQUENCE
        return Job(
            request_id=next(self.ids),
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new,
            seed=options.seed,
            sampling=options.sampling,
            deadline=deadline,
            priority=options.priority,
            cache_salt=options.cache_salt,
            stop_sequences=options.stop_sequences,
            flags=flags,
            public_id=secrets.token_hex(16),
            **fields,
        )
