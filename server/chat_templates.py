"""Choose the chat templates once at startup, with later system messages.

Agent clients add a system message after the first message (request
preparation merges the leading system and developer messages into one, so
every later one follows another role). Splash renders it where it occurs, as
a system turn in the template's own markup, though the official Qwen
templates raise for it and Unsloth's Qwen3.6 GGUF template drops it.

Every template the tokenizer defines is probed once at startup by rendering a
canary conversation whose later system message carries a marker:

- ``native``: the marker renders in place; the template is used unchanged.
- ``patched``: the template rejected or dropped the message, and a patch at
  the construct responsible (the ``raise_exception`` in the message loop's
  system branch, or the loop condition that skips system messages) renders
  it with the template's own system block. It is kept only if ordinary
  conversations still render byte-identically and the canary in place.
- ``unsupported``: the message renders out of place, no single such
  construct exists, the template renders something before its system block
  (such as a BOS token), or the patch failed a probe. A request with a later
  system message fails with a 400 instead of losing it.

A later system message may also declare tools, which request preparation
makes a message of its own, ``{"role": "system", "tools": [...]}``, ahead of
the message's text. The probe finds, without assuming any chat format's
markers, whether the template can declare them there: its own block for
``tools`` is copied to the start of its message loop, for such a message,
with ``tools`` set to the message's, and the copy is kept only if every
canary renders as it does without the declaration, with what the template
declares the same tools with at the top level between the turns before and
after it (``in_place``). A request whose template keeps no copy
(``top_level``) declares them with the top-level tools, which changes its
prompt from those on.

The probe also records the generation prompt under each reasoning effort, and
under other template variables a request first sets: a request's prompt must
end with it, it says whether generation starts in a think block, and the
engine keeps a turn's reusable state before it, since the next turn may
render it differently. It is found without assuming any chat format's
markers. The probe records too what a template writes from a reply's
reasoning through ``</think>``, which ends thinking where a budget runs out
unless --thinking-end-text sets the end, and whether a template frames each
text part of a message on its own, as Inkling 2's writes each as a message:
request preparation keeps a message's text parts apart for it, and joins
them for a template that renders them as their text joined or reads text
alone.

Requests and the probe share the reasoning efforts, template options and
alias retry defined here, so the probe renders exactly as requests do.
Tokenizer files and the tokenizer object are never modified.

A custom template, the source of the file --chat-template-file names,
replaces every template the tokenizer defines, named ones included, and is
probed as they are. The probe must find its generation prompt, without which
it would serve no request: Splash never falls back from it to the
tokenizer's.
"""

import json
import re
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, TemplateError, TemplateSyntaxError, meta, nodes
from jinja2.ext import Extension
from jinja2.lexer import Token

from .chat_format import QWEN, REASONING_EFFORTS
from .lru import LRUCache, memoized
from .tokenization import load_tokenizer

# Template arguments request preparation sets itself, and apply_chat_template's
# own controls: a request's template kwargs cannot set them.
RESERVED_TEMPLATE_KWARGS = frozenset(
    {
        "add_generation_prompt",
        "chat_template",
        "continue_final_message",
        "conversation",
        "documents",
        "messages",
        "return_dict",
        "tokenize",
        "tools",
    }
)
# Template options that cannot shape the generation prompt: those (the probe
# renders without tools) and preserve_thinking, which only changes history.
_HISTORY_OPTIONS = RESERVED_TEMPLATE_KWARGS | {"preserve_thinking"}
# Combinations of other template variables whose generation prompts are kept,
# at most this many. A request may make its variables as large as its body,
# and a template may render them into its generation prompt, so the variables
# and the prompts' text and tokens are kept within this many bytes too, as the
# server's other caches of request text are.
_PROBED_OPTIONS = 64
_PROBED_OPTIONS_BYTES = 8 * 1024 * 1024

# What Splash does with a later system message.
NATIVE = "native"
PATCHED = "patched"
UNSUPPORTED = "unsupported"
# What the unmodified template does with the canary's later system message.
RENDERS = "renders"
REJECTS = "rejects"
DROPS = "drops"
MISPLACES = "misplaces"
# Where the tools a later system message declares render.
IN_PLACE = "in_place"
TOP_LEVEL = "top_level"

LATER_SYSTEM_UNSUPPORTED = (
    "this model's chat template does not accept system messages after the first message"
)
TOOL_CALL_ID_NEEDED = (
    "this model's chat template names a tool's result by the call it answers"
)


class ChatTemplateError(ValueError):
    """No chat template Splash can serve: the tokenizer has none, or a custom
    one cannot be read or would serve no request."""


def read_template_file(path):
    """The custom chat template in the file at path: its UTF-8 text as
    written. Whether it serves requests is checked by ChatTemplates, which
    renders it as requests do."""
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise ChatTemplateError(
            f"cannot read the chat template {path}: {error.strerror or error}"
        ) from None
    try:
        source = data.decode()
    except UnicodeDecodeError as error:
        raise ChatTemplateError(
            f"the chat template {path} is not UTF-8: {error}"
        ) from None
    if not source.strip():
        raise ChatTemplateError(f"the chat template {path} is empty")
    return source


# What a template that rejects one of the REASONING_EFFORTS renders instead;
# one that rejects none renders by enable_thinking alone, or where it reads
# no enable_thinking, the least effort it takes (render_chat_template).
# Qwen3.8's takes low, medium and xhigh; Qwen4's low, high and xhigh.
REASONING_EFFORT_ALIASES = {
    "medium": "high",
    "high": "xhigh",
    "max": "xhigh",
    "minimal": "low",
}
# The efforts each template source has rejected, by enable_thinking
# (render_chat_template).
_REJECTED_EFFORTS = set()
# The least effort each template source takes where it reads no
# enable_thinking; None where it reads it, or takes none (_least_effort).
_LEAST_EFFORTS = {}


def template_options(
    *,
    reasoning_effort,
    preserve_thinking,
    tools,
    add_generation_prompt,
    enable_thinking=None,
):
    """Template variables exactly as request preparation passes them, before
    the request's other chat_template_kwargs. Whether the model thinks
    follows the request's own enable_thinking, else its effort, and both
    switches templates read say so: enable_thinking, and reasoning_effort,
    which some templates read alone: "none" without thinking, the effort with
    it, and absent for the template's default effort."""
    options = {"add_generation_prompt": add_generation_prompt}
    if enable_thinking is None and reasoning_effort is not None:
        enable_thinking = reasoning_effort != "none"
    if enable_thinking is not None:
        options["enable_thinking"] = enable_thinking
        if not enable_thinking:
            options["reasoning_effort"] = "none"
        elif reasoning_effort not in (None, "none"):
            options["reasoning_effort"] = reasoning_effort
    if preserve_thinking is not None:
        options["preserve_thinking"] = preserve_thinking
    if tools:
        options["tools"] = tools
    return options


def _least_effort(tokenizer, source):
    """The least of the REASONING_EFFORTS past none that the template
    `source` takes, where it reads no enable_thinking: what one that
    rejects "none" renders for a request that asks for no thinking, as
    nothing then turns its model's reasoning off. None for a template that
    reads enable_thinking, which turns thinking off by that alone, for one
    that takes no effort, and without a source. Found once a source, with a
    question's prompt."""
    if source is not None and source not in _LEAST_EFFORTS:
        least = None
        if not _template_reads(source, "enable_thinking"):
            for effort in REASONING_EFFORTS[1:]:
                try:
                    tokenizer.apply_chat_template(
                        [_ASK],
                        chat_template=source,
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort=effort,
                    )
                except Exception:  # templates reject what they like
                    continue
                least = effort
                break
        _LEAST_EFFORTS[source] = least
    return _LEAST_EFFORTS.get(source)


def render_chat_template(tokenizer, messages, options, *, chat_format=QWEN):
    """Render as requests and the startup probe do: a template that rejects
    the reasoning effort renders its alias instead (chat_format's
    effort_aliases), and one that rejects "none" while thinking is off
    renders by enable_thinking alone, or, where it reads no enable_thinking
    and so has no way to turn the reasoning off, the least effort it takes
    (_least_effort). A variable the template reads under another name
    (chat_format's template_variable_aliases) is passed under that name
    too. Returns the prompt and the alias it rendered in place of the
    effort; None where it rendered the effort itself, or "none" as thinking
    off.

    A template source that has rejected an effort renders its alias first
    after that: Jinja keeps a template's error in reference cycles with the
    frames of its traceback, which hold their callers', so each rejection
    would keep the request that met it until the cycle collector ran. The startup probe renders every effort as reasoning_effort passes
    it, so only an effort set in chat_template_kwargs meets a rejection,
    once."""
    aliases = chat_format.effort_aliases or REASONING_EFFORT_ALIASES
    options = {
        alias: options[name]
        for name, alias in chat_format.template_variable_aliases.items()
        if name in options
    } | options
    effort = options.get("reasoning_effort")
    # chat_template_kwargs may set the effort to any JSON value.
    aliased = isinstance(effort, str) and effort in aliases
    off = effort == "none" and options.get("enable_thinking") is False
    if not (aliased or off):
        return tokenizer.apply_chat_template(messages, **options), None
    source = options.get("chat_template")

    def instead():
        """The prompt of what the template renders in place of the effort it
        rejected, and that alias; None for thinking off by enable_thinking
        alone."""
        if aliased:
            alias = aliases[effort]
        else:
            alias = _least_effort(tokenizer, source)
        retry = {**options, "reasoning_effort": alias}
        if alias is None:
            del retry["reasoning_effort"]
        return tokenizer.apply_chat_template(messages, **retry), alias

    rejected = (source, effort, options.get("enable_thinking"))
    if source is not None and rejected in _REJECTED_EFFORTS:
        try:
            return instead()
        except TemplateError:
            pass  # Rendered again below, to fail as its own effort does.
    try:
        return tokenizer.apply_chat_template(messages, **options), None
    except TemplateError as error:
        try:
            rendered = instead()
        except TemplateError:
            # The alias is Splash's own fallback: the request reads what its
            # own effort met.
            raise error from None
    if source is not None:
        _REJECTED_EFFORTS.add(rejected)
    return rendered


@dataclass(frozen=True, slots=True)
class ChatTemplate:
    source: str
    # NATIVE, PATCHED or UNSUPPORTED.
    later_system: str
    # RENDERS, REJECTS, DROPS or MISPLACES.
    original: str
    # The generation prompt's text and tokens by the options that shape it
    # (_generation_key), for each reasoning effort; absent where the probes
    # disagree, or where it is empty and the model does not open its own
    # message.
    generation_prompts: dict
    # The same for other options, probed on first use.
    probe: Callable
    # What the reasoning efforts do to a question's prompt, and the listed
    # effort each renders like (_reasoning).
    reasoning: dict
    effort_names: dict
    # What the template writes from a reasoning's end through its close, such
    # as Qwen's line break and </think>; None where the probe found none.
    thinking_end: str | None
    # Whether it reads reasoning_effort, which a request's chat_template_kwargs
    # can set over Splash's own: one that reads only enable_thinking, as
    # Qwen3.6's does, renders without it.
    reads_effort: bool
    # The source that also declares the tools a later system message
    # carries where it occurs (_declaring); None where the template cannot,
    # and those tools render with the top-level ones.
    declaring_source: str | None
    # Whether it frames each text part of a message on its own
    # (_frames_text_parts).
    frames_text_parts: bool
    # Whether it reads response_format, the request's response format as a
    # Chat request states it: such a template is given it, to tell the model
    # of the answer the grammar holds it to, as Muse Glimmer's writes a JSON
    # schema into its system message. Any other is given none, and the
    # prompt says nothing of the format.
    reads_response_format: bool
    # Whether it renders a tool's result only with the id of a call
    # (_needs_tool_call_id): a tool message without a tool_call_id is then
    # refused by name before the template would raise on it.
    needs_tool_call_id: bool

    @property
    def later_tools(self):
        """IN_PLACE or TOP_LEVEL: where a later system message's tools render."""
        return TOP_LEVEL if self.declaring_source is None else IN_PLACE

    def accepts(self, messages):
        """Whether requests with these normalized messages are served: a
        system message after the first needs a template that renders it."""
        return self.later_system != UNSUPPORTED or all(
            message["role"] != "system" for message in messages[1:]
        )

    def generation_prompt(self, options):
        """The text and tokens add_generation_prompt appends under these
        request options; empty where the probe found none."""
        key = _generation_key(options)
        found = self.generation_prompts.get(key)
        return found if found is not None else self.probe(key)


# What /v1/models reports of reasoning where a request's effort decides
# nothing: no efforts, so that a client offers none.
NO_REASONING = {"thinks": None, "efforts": [], "default": None}


def tokenizer_reasoning(directory, chat_format):
    """What /v1/models reports of reasoning for a model no server has started
    (Frontend.reasoning, under no server default): its tokenizer's default
    template's (ChatTemplate.reasoning). The tokenizer is loaded from
    directory as a start loads it, but for its vocabulary, which no template
    reads and which takes the load's time (0.3 to 0.8 s of it, against
    0.05): an empty tokenizer.json stands in for its own. The installer
    records the report for the desktop app."""
    if not chat_format.reasoning_switch:
        return dict(NO_REASONING)
    from tokenizers import Tokenizer, models

    directory = Path(directory)
    with tempfile.TemporaryDirectory(prefix="splash-template-") as scratch:
        if (directory / "tokenizer.json").exists():
            for file in directory.iterdir():
                if file.name != "tokenizer.json":
                    (Path(scratch) / file.name).symlink_to(file.resolve())
            (Path(scratch) / "tokenizer.json").write_text(
                Tokenizer(models.BPE()).to_str()
            )
            directory = Path(scratch)
        tokenizer = load_tokenizer(directory)
    templates = ChatTemplates(
        tokenizer, opens_own_message=chat_format.opens_own_message
    )
    return dict(templates.select(None).reasoning)


class ChatTemplates:
    """The tokenizer's templates, or a custom one in their place, probed and
    chosen once at startup."""

    def __init__(
        self, tokenizer, *, override=None, opens_own_message=False, chat_format=QWEN
    ):
        """override, a custom template's source (read_template_file), is the
        one template every request renders with, in place of all the
        tokenizer defines. opens_own_message: the model opens its own
        message (ChatFormat.opens_own_message), so its templates' generation
        prompt is empty."""
        if override is not None:
            named = {None: override}
        else:
            defined = tokenizer.chat_template
            named = dict(defined) if isinstance(defined, dict) else {None: defined}
            if isinstance(defined, dict) and "default" not in named:
                raise ChatTemplateError(
                    "the tokenizer's named chat templates have no default"
                )
            if not all(isinstance(source, str) and source for source in named.values()):
                raise ChatTemplateError("the tokenizer defines no chat template")
        render, encode = _renderer(tokenizer, chat_format), _encoder(tokenizer)
        prepared = {}
        for source in named.values():
            if source not in prepared:
                prepared[source] = _prepare(
                    render,
                    encode,
                    source,
                    opens_own_message,
                    chat_format.think_close,
                    chat_format.effort_aliases or REASONING_EFFORT_ALIASES,
                )
        self.templates = {name: prepared[source] for name, source in named.items()}
        if override is not None:
            _require_generation_prompt(render, self.templates[None])

    def select(self, tools):
        """The template the tokenizer itself would choose for this request."""
        if None in self.templates:
            return self.templates[None]
        if tools and "tool_use" in self.templates:
            return self.templates["tool_use"]
        return self.templates["default"]

    @property
    def frames_text_parts(self):
        """Whether a message's text parts reach the template apart: where
        every template frames each on its own, as request preparation
        decides before the request's tools choose among named ones."""
        return all(template.frames_text_parts for template in self.templates.values())

    def status(self):
        """What /status reports of the templates: where a later system
        message renders, and where its tools do, by name for named ones."""
        keys = ("later_system", "later_tools")
        if None in self.templates:
            return {key: getattr(self.templates[None], key) for key in keys}
        return {
            key: {
                name: getattr(template, key)
                for name, template in self.templates.items()
            }
            for key in keys
        }

    def describe(self):
        """One line for the startup log."""
        return " · ".join(
            ("" if name is None else f"{name} ")
            + _DESCRIPTIONS[template.later_system].format(template.original)
            + ", "
            + _DECLARATIONS[template.later_tools]
            + ", "
            + _generation_description(template.generation_prompts)
            for name, template in self.templates.items()
        )


# Startup log text for each outcome; {} names what the unmodified template
# does with a later system message.
_DESCRIPTIONS = {
    NATIVE: "renders later system messages in place",
    PATCHED: (
        "patched to render later system messages in place "
        "(the original template {} them)"
    ),
    UNSUPPORTED: (
        "requests with later system messages are rejected "
        "(the original template {} them)"
    ),
}
_DECLARATIONS = {
    IN_PLACE: "declares later tools in place",
    TOP_LEVEL: "declares later tools with the top-level tools",
}


def _generation_description(prompts):
    """Startup log text for the generation prompts the probe found: their
    token counts across reasoning efforts."""
    counts = sorted({len(tokens) for _text, tokens in prompts.values()})
    if not counts:
        return "generation prompt unknown"
    if counts[0] != counts[-1]:
        return f"generation prompt {counts[0]}-{counts[-1]} tokens"
    return f"generation prompt {counts[0]} {'token' if counts[0] == 1 else 'tokens'}"


def _renderer(tokenizer, chat_format=QWEN):
    def render(source, messages, options):
        return render_chat_template(
            tokenizer,
            messages,
            {**options, "chat_template": source, "tokenize": False},
            chat_format=chat_format,
        )[0]

    return render


def _encoder(tokenizer):
    def encode(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    return encode


def _require_generation_prompt(render, template):
    """Raise unless the probe found a custom template's generation prompt
    for a request that sets no template option. Every prompt must end with
    the one the probe found (the frontend's 400 otherwise), so a template
    without one, or one that cannot render one of the probe's conversations,
    would start a server that refuses every chat request. The refusal names
    the first of them the template cannot render, with the template's own
    error."""
    options = _effort_options(None)
    if _generation_key(options) in template.generation_prompts:
        return
    prompts = [f"of {name}" for name in _FOLLOWED]
    reason = (
        f"it must end the prompt {', '.join(prompts[:-1])} and {prompts[-1]} "
        "with the same generation prompt"
    )
    for name, messages in _FOLLOWED.items():
        try:
            render(template.source, messages, options)
        except TemplateSyntaxError as error:
            reason = f"line {error.lineno}: {error.message}"
        except Exception as error:  # templates raise what they like
            reason = f"it cannot render {name}: {error}"
        else:
            continue
        break
    raise ChatTemplateError(f"the custom chat template serves no request: {reason}")


def _prepare(render, encode, source, opens_own_message, think_close, effort_aliases):
    original = _original(render, source)
    later_system = UNSUPPORTED
    if original == RENDERS:
        later_system = NATIVE
    elif original in (REJECTS, DROPS):
        patched = _patch(render, source, original)
        if patched is not None and _verified(render, source, patched):
            source, later_system = patched, PATCHED

    probed = LRUCache(_PROBED_OPTIONS_BYTES, _PROBED_OPTIONS)
    lock = threading.Lock()

    def probe(key):
        def generation_prompt():
            options = {**json.loads(key), "add_generation_prompt": True}
            found = _generation_prompt(
                render, encode, source, options, opens_own_message
            ) or ("", ())
            return found, _probed_bytes(key, found)

        return memoized(probed, lock, key, generation_prompt)

    return ChatTemplate(
        source,
        later_system,
        original,
        _generation_prompts(render, encode, source, opens_own_message),
        probe,
        *_reasoning(render, source, effort_aliases),
        _thinking_end(render, source, think_close),
        _template_reads(source, "reasoning_effort"),
        _declaring(render, source),
        _frames_text_parts(render, source),
        _template_reads(source, "response_format"),
        _needs_tool_call_id(render, source),
    )


def _declaring(render, source):
    """The source that also declares the tools a later system message
    carries where it occurs (_declaration_copy), kept only if it declares
    them in place (_declares_in_place); None otherwise."""
    candidate = _declaration_copy(source)
    if candidate is not None and _declares_in_place(render, source, candidate):
        return candidate
    return None


def _template_reads(source, variable):
    """Whether the template reads the variable; not one that Jinja cannot
    compile, which renders no request."""
    try:
        return variable in meta.find_undeclared_variables(_ENVIRONMENT.parse(source))
    except TemplateError:
        return False


def _thinking_end(render, source, think_close):
    """What the template writes from the end of a reply's reasoning through
    its close (think_close), such as Qwen's line break then </think>. None
    where the template renders no reasoning in a turn, or no close after
    it."""
    rendered = _outcome(
        render,
        source,
        [_SYSTEM, _ASK, _CALL, _RESULT],
        template_options(
            reasoning_effort=None,
            preserve_thinking=None,
            tools=_TOOLS,
            add_generation_prompt=False,
        ),
    )
    reasoning = _CALL["reasoning_content"]
    start = rendered.find(reasoning) if isinstance(rendered, str) else -1
    end = rendered.find(think_close, start) if start >= 0 else -1
    if end < 0:
        return None
    return rendered[start + len(reasoning) : end + len(think_close)]


def _needs_tool_call_id(render, source):
    """Whether the template renders a tool's result only with the id of a
    call: it renders the canary's result with its tool_call_id and raises
    on it without one, as Muse Glimmer's does, which names the tool in the
    result's header and finds the name by the id. Qwen's, Flint's and
    Inkling 2's render a result that states none."""
    options = template_options(
        reasoning_effort=None,
        preserve_thinking=None,
        tools=_TOOLS,
        add_generation_prompt=True,
    )

    def rendered(result):
        return _outcome(render, source, [_SYSTEM, _ASK, _CALL, result], options)

    unnamed = {key: value for key, value in _RESULT.items() if key != "tool_call_id"}
    return isinstance(rendered(_RESULT), str) and not isinstance(rendered(unnamed), str)


def _frames_text_parts(render, source):
    """Whether the template frames each text part of a message on its own:
    it renders a message's text as one part as it renders the text, and as
    two parts otherwise than their text joined, as Inkling 2's writes each
    part as a message of its own. Request preparation keeps a message's text
    parts apart for such a template and joins them for any other
    (normalize_messages), as Qwen's templates join them themselves and
    Flint's reads text alone."""
    options = template_options(
        reasoning_effort=None,
        preserve_thinking=None,
        tools=_TOOLS,
        add_generation_prompt=False,
    )

    def rendered(content):
        messages = [_SYSTEM, _ASK, _CALL, _RESULT, _THOUGHT, _NEXT]
        return _outcome(
            render,
            source,
            [
                {**message, "content": content(message["content"])}
                if message["content"]
                else message
                for message in messages
            ],
            options,
        )

    text = rendered(lambda text: text)
    parted = rendered(lambda text: [{"type": "text", "text": text}] * 2)
    return (
        isinstance(text, str)
        and rendered(lambda text: [{"type": "text", "text": text}]) == text
        and isinstance(parted, str)
        and parted != rendered(lambda text: text * 2)
    )


# Probe conversations. Leading system messages are already merged, as request
# preparation merges them; images use the canonical request part.
_MARKER = "Splash later-system canary 5d0c8e"
_SYSTEM = {"role": "system", "content": "Leading instructions"}
_ASK = {"role": "user", "content": "First question"}
_ANSWER = {"role": "assistant", "content": "First answer"}
_LATER = {"role": "system", "content": _MARKER}
_NEXT = {"role": "user", "content": "Next question"}
_THOUGHT = {"role": "assistant", "content": "First answer", "reasoning_content": "Hm"}
_CALL = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "Look it up",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": {"key": "alpha"}},
        }
    ],
}
_RESULT = {"role": "tool", "tool_call_id": "call_1", "content": "beta"}
_IMAGE = {
    "role": "user",
    "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
        {"type": "text", "text": "Describe it"},
    ],
}
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a key.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
    }
]
# A later system message's declaration of a tool the top-level tools do not
# hold, as request preparation makes it (normalize_messages).
_DECLARED = [
    {
        "type": "function",
        "function": {
            "name": "fetch",
            "description": "Fetch a page.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    }
]
_DECLARATION = {"role": "system", "tools": _DECLARED}
# The turns before and after a later declaration: a question after a reasoned
# answer, with and without a system prompt, and a tool's result, which the
# model goes on from.
_DECLARATION_CANARIES = (
    ([_SYSTEM, _ASK, _THOUGHT], [_NEXT]),
    ([_ASK, _ANSWER], [_NEXT]),
    ([_SYSTEM, _ASK, _CALL, _RESULT], []),
)
# Pairs of a canary and the same conversation without its later system message.
_CANARIES = (
    ([_SYSTEM, _ASK, _ANSWER, _LATER, _NEXT], [_SYSTEM, _ASK, _ANSWER, _NEXT]),
    ([_ASK, _ANSWER, _LATER, _NEXT], [_ASK, _ANSWER, _NEXT]),
)
_ORDINARY = (
    [_ASK],
    [_SYSTEM, _ASK],
    [_SYSTEM, _ASK, _THOUGHT, _NEXT],
    [_SYSTEM, _ASK, _CALL, _RESULT],
    [_SYSTEM, _ASK, _CALL, _RESULT, _THOUGHT, _NEXT],
    [_SYSTEM, _IMAGE],
)
_OPTIONS = (
    *(
        template_options(
            reasoning_effort=effort,
            preserve_thinking=preserve,
            tools=tools,
            add_generation_prompt=True,
        )
        for tools in (None, _TOOLS)
        for effort in (None, *REASONING_EFFORTS)
        for preserve in (None, True, False)
    ),
    {"add_generation_prompt": False},
)


# Conversations the generation prompt must be the same for, each by what a
# refusal calls it: a question, a follow-up after a reasoned answer, and a
# tool result.
_FOLLOWED = {
    "a question": [_ASK],
    "a follow-up": [_SYSTEM, _ASK, _THOUGHT, _NEXT],
    "a tool result": [_SYSTEM, _ASK, _CALL, _RESULT],
}


def _generation_key(options):
    """The template options that can shape the generation prompt."""
    return json.dumps(
        {
            name: value
            for name, value in options.items()
            if name not in _HISTORY_OPTIONS
        },
        sort_keys=True,
    )


def _effort_options(effort):
    """A request's template options with this reasoning effort alone."""
    return template_options(
        reasoning_effort=effort,
        preserve_thinking=None,
        tools=None,
        add_generation_prompt=True,
    )


def _reasoning(render, source, effort_aliases):
    """What the reasoning efforts do to a question's prompt, as /v1/models
    reports it, and each effort's name there. The report: whether a request
    that sends none thinks; the efforts besides none that the template
    renders, and differently, each named by the one of those rendering alike
    that its alias does not stand in for, none where all render alike; and
    the one a request that sends none renders like, None where it is none of
    them. The names: each effort that renders like one of them -> that one.
    An effort's alias is effort_aliases's, the format's."""

    def rendered(effort):
        options = _effort_options(effort)
        return tuple(
            _outcome(render, source, messages, options)
            for messages in ([_ASK], [_SYSTEM, _ASK])
        )

    groups = {}
    for effort in REASONING_EFFORTS:
        if effort != "none":
            prompts = rendered(effort)
            # An effort the template rejects renders no prompt (_outcome).
            if all(isinstance(prompt, str) for prompt in prompts):
                groups.setdefault(prompts, []).append(effort)
    names = {}
    if len(groups) > 1:
        for group in groups.values():
            name = next(e for e in group if effort_aliases.get(e) not in group)
            names |= dict.fromkeys(group, name)
    default = rendered(None)
    return {
        "thinks": default != rendered("none"),
        "efforts": list(dict.fromkeys(names.values())),
        "default": names.get(groups.get(default, [None])[0]),
    }, names


def _generation_prompts(render, encode, source, opens_own_message):
    """The generation prompt for each reasoning effort a request can pass."""
    prompts = {}
    for effort in (None, *REASONING_EFFORTS):
        options = _effort_options(effort)
        if found := _generation_prompt(
            render, encode, source, options, opens_own_message
        ):
            prompts[_generation_key(options)] = found
    return prompts


def _generation_prompt(render, encode, source, options, opens_own_message):
    """What add_generation_prompt appends under these options, with its
    tokens: kept where every probe conversation renders as a prefix of its
    prompt and gains the same text, non-empty unless the model opens its own
    message."""
    texts = set()
    for messages in _FOLLOWED.values():
        prompt = _outcome(render, source, messages, options)
        history = _outcome(
            render, source, messages, {**options, "add_generation_prompt": False}
        )
        if not (
            isinstance(prompt, str)
            and isinstance(history, str)
            and prompt.startswith(history)
        ):
            return None
        texts.add(prompt[len(history) :])
    if len(texts) == 1 and ((text := texts.pop()) or opens_own_message):
        return text, tuple(encode(text))
    return None


def _probed_bytes(key, found):
    """The bytes a probed generation prompt keeps: its key, and the text and
    tokens found for it, a tuple of ints."""
    text, tokens = found
    return (
        sys.getsizeof(key)
        + sys.getsizeof(text)
        + sys.getsizeof(tokens)
        + sum(map(sys.getsizeof, tokens))
    )


def _outcome(render, source, messages, options):
    try:
        return render(source, messages, options)
    except Exception as error:  # templates reject some options themselves
        return type(error), str(error)


def _in_place(rendered):
    marker = rendered.find(_MARKER)
    before = rendered.find(_ANSWER["content"])
    after = rendered.find(_NEXT["content"])
    return (
        rendered.count(_MARKER) == 1
        and 0 <= before
        and before + len(_ANSWER["content"]) <= marker
        and marker + len(_MARKER) <= after
    )


def _original(render, source):
    """How the unmodified template treats the canaries' later system message."""
    for canary, _ in _CANARIES:
        try:
            rendered = render(source, canary, {"add_generation_prompt": True})
        except Exception:
            return REJECTS
        if _MARKER not in rendered:
            return DROPS
        if not _in_place(rendered):
            return MISPLACES
    return RENDERS


def _verified(render, original, patched):
    """Ordinary conversations render byte-identically, and wherever the
    original renders a canary's conversation, the patch renders the canary
    in place."""
    for options in _OPTIONS:
        for messages in _ORDINARY:
            if _outcome(render, original, messages, options) != _outcome(
                render, patched, messages, options
            ):
                return False
        for canary, without in _CANARIES:
            if not isinstance(_outcome(render, original, without, options), str):
                continue
            rendered = _outcome(render, patched, canary, options)
            if not isinstance(rendered, str) or not _in_place(rendered):
                return False
    return True


def _declares_in_place(render, source, candidate):
    """Under every option, wherever the template renders a declaration
    canary's turns before it as a prefix of the conversation without it, the
    candidate renders the canary as that conversation with what the template
    declares the same tools with at the top level (_declaration) where those
    turns end: not a byte before or after it changed. Where the template
    renders the earlier turns otherwise once a later one follows, as
    Qwen3.6's does unless preserve_thinking is true, no prefix stays to keep,
    and the canary is not checked there (66 of its 147 with each option for
    Qwen3.6, none for Inkling 2 or Flint)."""
    for options in _OPTIONS:
        declaration = _declaration(render, source, options)
        for before, after in _DECLARATION_CANARIES:
            plain = _outcome(render, source, before + after, options)
            history = _outcome(
                render, source, before, {**options, "add_generation_prompt": False}
            )
            if not (
                isinstance(plain, str)
                and isinstance(history, str)
                and plain.startswith(history)
            ):
                continue
            late = _outcome(render, candidate, [*before, _DECLARATION, *after], options)
            if declaration is None or late != (
                history + declaration + plain[len(history) :]
            ):
                return False
    return True


def _declaration(render, source, options):
    """What the template declares _DECLARED with at the top level under these
    options: the text the tools add ahead of a question. None where they add
    none naming the tool, or add it elsewhere."""
    options = {**options, "add_generation_prompt": False}
    bare = _outcome(
        render, source, [_ASK], {k: v for k, v in options.items() if k != "tools"}
    )
    headed = _outcome(render, source, [_ASK], {**options, "tools": _DECLARED})
    if not (
        isinstance(bare, str) and isinstance(headed, str) and headed.endswith(bare)
    ):
        return None
    text = headed[: len(headed) - len(bare)]
    return text if _DECLARED[0]["function"]["name"] in text else None


def _system_block(render, source):
    """The template's own block around a system message's content.

    It is what a leading system message adds to the front of a one-question
    conversation without tools or thinking instructions, so a template that
    renders anything before its system block, such as a BOS token, is not
    patched.
    """
    ask = [_ASK]
    options = template_options(
        reasoning_effort="none",
        preserve_thinking=None,
        tools=None,
        add_generation_prompt=False,
    )
    try:
        with_system = render(
            source, [{"role": "system", "content": _MARKER}, *ask], options
        )
        without = render(source, ask, options)
    except Exception:
        return None
    if not with_system.endswith(without):
        return None
    block = with_system[: len(with_system) - len(without)]
    if block.count(_MARKER) != 1:
        return None
    return block.split(_MARKER)


def _literal(text):
    """A Jinja string literal for text."""
    return "'" + text.encode("unicode_escape").decode("ascii").replace("'", "\\'") + "'"


def _patch(render, source, original):
    """The template with its rejecting or dropping construct replaced, or None."""
    # Jinja lexes CRLF and CR as LF and renders them so; tags are located in
    # the source as it lexes.
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    try:
        tree = _ENVIRONMENT.parse(source)
    except TemplateSyntaxError:
        return None
    spans = _tag_spans(source)
    find = _rejections if original == REJECTS else _skips
    # The one construct responsible, as a tag; none or several is no patch.
    constructs = {
        spans[node.lineno]: variable
        for loop, variable in _message_loops(tree)
        for node in find(loop, variable)
    }
    if len(constructs) != 1:
        return None
    block = _system_block(render, source)
    if block is None:
        return None
    (((start, end), variable),) = constructs.items()
    prefix, suffix = block
    # The later system message, rendered as the template renders a system
    # message: its own block around the trimmed content.
    later = (
        f"{{{{- {_literal(prefix)} + ({variable}.content|trim) + "
        f"{_literal(suffix)} -}}}}"
    )
    if original == REJECTS:
        # Render where the template raised; its own guard (not the first
        # message, or past the merged leading messages) still applies.
        replacement = later
    else:
        # Render ahead of the condition that skipped the message. Leading
        # system messages are merged into the first message, so every system
        # message after the first is a later one.
        text = source[start:end]
        head = _STATEMENT_HEAD.match(text).group()
        replacement = (
            f"{head}if not loop.first and {variable}.role == 'system' %}}"
            f"{later}{head}el{text[len(head) :]}"
        )
    return source[:start] + replacement + source[end:]


def _declaration_copy(source):
    """The template with its block that declares tools also at the start of
    its message loop, for a system message that carries tools, as the
    message's: the one if, outside the loop, whose condition reads tools,
    copied whole, after which the message renders nothing else. None where
    the template has not one such block and one loop over messages."""
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    try:
        tree = _ENVIRONMENT.parse(source)
    except TemplateSyntaxError:
        return None
    loops = list(_message_loops(tree))
    nested = {id(node) for loop, _ in loops for node in loop.find_all(nodes.For)}
    loops = [(loop, variable) for loop, variable in loops if id(loop) not in nested]
    inside = {id(node) for loop, _ in loops for node in loop.find_all(nodes.If)}
    guards = [
        node
        for node in tree.find_all(nodes.If)
        if id(node) not in inside and _reads(node.test, "tools")
    ]
    # An elif is an If of its own, as is an if within the block.
    within = {id(node) for branch in tree.find_all(nodes.If) for node in branch.elif_}
    within |= {id(node) for guard in guards for node in guard.find_all(nodes.If)}
    guards = [guard for guard in guards if id(guard) not in within]
    if len(loops) != 1 or len(guards) != 1:
        return None
    ((loop, variable),), (guard,) = loops, guards
    spans = _tag_spans(source)
    depth = 0
    for left, right in spans[guard.lineno :]:
        statement = _STATEMENT.match(source, left, right)
        keyword = statement and statement.group(1)
        depth += (keyword == "if") - (keyword == "endif")
        if not depth:
            break
    else:
        return None
    block = source[spans[guard.lineno][0] : right]
    start, body = spans[loop.lineno]
    # The loop's tag strips what follows it as before, now after the copy.
    close = _STATEMENT_TAIL.search(source, start, body).group()
    copy = (
        f"{{% if {variable}.role == 'system' and {variable}.tools %}}"
        f"{{% with tools = {variable}.tools %}}{block}{{% endwith %}}"
        f"{{% continue %}}{{% endif {close}"
    )
    return source[:body] + copy + source[body:]


# Structural matching. Jinja parses the template to find the construct, and
# lexes it to locate the tag the construct was parsed from.


class _Generation(Extension):
    """transformers' ``{% generation %}`` block, parsed as a plain scope."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


class _TagNumbers(Extension):
    """Numbers each parsed node by the tag it starts in, in place of its line,
    so ``_tag_spans(source)[node.lineno]`` is where it was written."""

    def filter_stream(self, stream):
        number = -1
        for token in stream:
            if token.type in ("variable_begin", "block_begin"):
                number += 1
            yield Token(number, token.type, token.value)


_ENVIRONMENT = Environment(
    extensions=["jinja2.ext.loopcontrols", _Generation, _TagNumbers]
)
_STATEMENT_HEAD = re.compile(r"\{%[-+]?\s*")
_STATEMENT = re.compile(r"\{%[-+]?\s*(\w+)")
_STATEMENT_TAIL = re.compile(r"[-+]?%\}$")


def _tag_spans(source):
    """Where each expression and statement tag is, in the order Jinja lexes
    them (so strings, comments and raw sections are Jinja's own)."""
    spans, cursor = [], 0
    for _, token, value in _ENVIRONMENT.lex(source):
        # Tokens follow each other, except for whitespace a "-" strips.
        position = source.index(value, cursor)
        cursor = position + len(value)
        if token in ("variable_begin", "block_begin"):
            start = position
        elif token in ("variable_end", "block_end"):
            # "-%}" and "-}}" take the whitespace they strip; the tag does not.
            spans.append((start, position + len(value.rstrip())))
    return spans


def _message_loops(tree):
    """(loop, variable) of each ``for`` over ``messages``."""
    for loop in tree.find_all(nodes.For):
        if (
            isinstance(loop.target, nodes.Name)
            and isinstance(loop.iter, nodes.Name)
            and loop.iter.name == "messages"
            and loop.test is None
        ):
            yield loop, loop.target.name


def _within(body, kind):
    """The nodes of a kind in a body, at any depth."""
    for node in body:
        if isinstance(node, kind):
            yield node
        yield from node.find_all(kind)


def _reads(expression, name):
    """Whether an expression reads the variable `name`."""
    return any(
        node.name == name
        for node in (expression, *expression.find_all(nodes.Name))
        if isinstance(node, nodes.Name)
    )


def _terms(node, operator):
    """The operands of a chain of ``and`` or ``or``."""
    if isinstance(node, operator):
        return [*_terms(node.left, operator), *_terms(node.right, operator)]
    return [node]


def _compares_role(node, variable, op):
    """Whether node is ``variable.role <op> 'system'`` (attribute or item)."""
    if not (
        isinstance(node, nodes.Compare)
        and len(node.ops) == 1
        and node.ops[0].op == op
        and node.ops[0].expr == nodes.Const("system")
    ):
        return False
    subject = node.expr
    if isinstance(subject, nodes.Getattr):
        name, target = subject.attr, subject.node
    elif isinstance(subject, nodes.Getitem) and isinstance(subject.arg, nodes.Const):
        name, target = subject.arg.value, subject.node
    else:
        return False
    return name == "role" and target == nodes.Name(variable, "load")


def _rejections(loop, variable):
    """The raise_exception calls in the loop's branches for system messages;
    each ``elif`` is an ``If`` node of its own."""
    for branch in _within(loop.body, nodes.If):
        if any(
            _compares_role(term, variable, "eq")
            for term in _terms(branch.test, nodes.Or)
        ):
            for output in _within(branch.body, nodes.Output):
                for call in output.nodes:
                    if isinstance(call, nodes.Call) and call.node == nodes.Name(
                        "raise_exception", "load"
                    ):
                        yield call


def _skips(loop, variable):
    """The condition directly in the loop that excludes system messages."""
    for node in loop.body:
        if (
            isinstance(node, nodes.If)
            and not node.elif_
            and not node.else_
            and any(
                _compares_role(term, variable, "ne")
                for term in _terms(node.test, nodes.And)
            )
        ):
            yield node
