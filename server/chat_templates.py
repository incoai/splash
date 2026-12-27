"""Choose the chat templates once at startup: each is probed with canary
conversations, and patched where it rejects or drops a later system message."""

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

from .chat_format import REASONING_EFFORTS, THINK_END, known_effort
from .lru import LRUCache, memoized
from .tokenization import load_tokenizer

# Set by request preparation or apply_chat_template: a request's kwargs cannot.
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
# Options that cannot shape the generation prompt; the probe renders no tools.
_HISTORY_OPTIONS = RESERVED_TEMPLATE_KWARGS | {"preserve_thinking"}
# How many combinations of options keep their generation prompts, and in how
# many bytes: a request sizes both.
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
    """No chat template Splash can serve."""


def read_template_file(path):
    """The UTF-8 text of a custom chat template, which ChatTemplates checks."""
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


# What renders in place of an effort the template rejects.
REASONING_EFFORT_ALIASES = {
    "medium": "high",
    "high": "xhigh",
    "max": "xhigh",
    "minimal": "low",
}
# By template source and enable_thinking. An effort is not tried again, as each
# error Jinja raises keeps its request alive in reference cycles.
_REJECTED_EFFORTS = set()
# By template source (_least_effort).
_LEAST_EFFORTS = {}


def template_options(
    *,
    reasoning_effort,
    preserve_thinking,
    tools,
    add_generation_prompt,
    enable_thinking=None,
):
    """Template variables as request preparation passes them; a template may
    read either switch alone, so "none" says no thinking to both."""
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
    """The least effort past none that a template without enable_thinking
    takes, which it renders for no thinking; None for any other."""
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


def render_chat_template(tokenizer, messages, options, efforts=()):
    """Render as requests and the startup probe do, returning the prompt and
    the alias rendered in place of the effort, if any: the one of the model's own
    `efforts` (ChatFormat), or where it states none, what the template takes."""
    effort = options.get("reasoning_effort")
    if (own := known_effort(effort, efforts)) != effort:
        options = {**options, "reasoning_effort": own}
        return render_chat_template(tokenizer, messages, options)[0], own
    # chat_template_kwargs may set the effort to any JSON value.
    aliased = isinstance(effort, str) and effort in REASONING_EFFORT_ALIASES
    off = effort == "none" and options.get("enable_thinking") is False
    if not (aliased or off):
        return tokenizer.apply_chat_template(messages, **options), None
    source = options.get("chat_template")

    def instead():
        """The prompt and alias rendered in place of the effort rejected."""
        if aliased:
            alias = REASONING_EFFORT_ALIASES[effort]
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
            # The request reads what its own effort met, not the alias.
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
    # Text and tokens by _generation_key; absent where the probes disagree.
    generation_prompts: dict
    # The same for other options, on first use.
    probe: Callable
    # As _reasoning returns them.
    reasoning: dict
    effort_names: dict
    # From a reasoning's end through its close; None where there is none.
    thinking_end: str | None
    reads_effort: bool
    # It also declares a later system message's tools in place; None where it
    # cannot, and they render with the top-level ones.
    declaring_source: str | None
    frames_text_parts: bool
    reads_response_format: bool
    needs_tool_call_id: bool

    @property
    def later_tools(self):
        """IN_PLACE or TOP_LEVEL: where a later system message's tools render."""
        return TOP_LEVEL if self.declaring_source is None else IN_PLACE

    def accepts(self, messages):
        """Whether the template renders these normalized messages."""
        return self.later_system != UNSUPPORTED or all(
            message["role"] != "system" for message in messages[1:]
        )

    def generation_prompt(self, options):
        """The generation prompt's text and tokens under these options, if any."""
        key = _generation_key(options)
        found = self.generation_prompts.get(key)
        return found if found is not None else self.probe(key)


# Where a request's effort decides nothing, so that a client offers none.
NO_REASONING = {"thinks": None, "efforts": [], "default": None, "off": False}


def tokenizer_reasoning(directory, chat_format):
    """ChatTemplate.reasoning without a server, loaded without the vocabulary."""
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
        tokenizer,
        override=chat_format.template,
        opens_own_message=chat_format.opens_own_message,
        efforts=chat_format.efforts,
    )
    return dict(templates.select(None).reasoning)


class ChatTemplates:
    """The tokenizer's templates, or a custom one in place of them all."""

    def __init__(
        self, tokenizer, *, override=None, opens_own_message=False, efforts=()
    ):
        """override is a custom template's source; a model that opens_own_message
        has an empty generation prompt; efforts are the model's own (ChatFormat)."""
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
        render, encode = _renderer(tokenizer, efforts), _encoder(tokenizer)
        prepared = {}
        for source in named.values():
            if source not in prepared:
                prepared[source] = _prepare(
                    render, encode, source, opens_own_message, efforts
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
        """Whether every template frames a message's text parts apart, as the
        parts are prepared before one is chosen."""
        return all(template.frames_text_parts for template in self.templates.values())

    def status(self):
        """What /status reports, by name for named templates."""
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


# {} names what the unmodified template does with a later system message.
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
    """The generation prompts' token counts across reasoning efforts."""
    counts = sorted({len(tokens) for _text, tokens in prompts.values()})
    if not counts:
        return "generation prompt unknown"
    if counts[0] != counts[-1]:
        return f"generation prompt {counts[0]}-{counts[-1]} tokens"
    return f"generation prompt {counts[0]} {'token' if counts[0] == 1 else 'tokens'}"


def _renderer(tokenizer, efforts=()):
    def render(source, messages, options):
        options = {**options, "chat_template": source, "tokenize": False}
        return render_chat_template(tokenizer, messages, options, efforts)[0]

    return render


def _encoder(tokenizer):
    def encode(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    return encode


def _require_generation_prompt(render, template):
    """Raise unless the probe found a custom template's generation prompt."""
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


def _prepare(render, encode, source, opens_own_message, efforts):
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
        *_reasoning(render, source, efforts),
        _thinking_end(render, source),
        _template_reads(source, "reasoning_effort"),
        _declaring(render, source),
        _frames_text_parts(render, source),
        _template_reads(source, "response_format"),
        _needs_tool_call_id(render, source),
    )


def _declaring(render, source):
    """The source that also declares a later system message's tools, or None."""
    # Qwen4 has multiple message loops and shares the first system frame
    # between the reasoning effort and the tool list. Only the final loop
    # writes messages. Reuse its own macro in a new frame at that position.
    role = "{%- if role in ('system', 'user') -%}"
    if (
        "{%- macro render_tools(tools) -%}" in source
        and "Reasoning effort is set to " in source
        and source.count(role) == 1
    ):
        candidate = source.replace(
            role,
            r"""{%- if role == 'system' and message.get('tools') -%}
            {{- '<|im_start|>system\n' + render_tools(message.tools) + '<|im_end|>\n' -}}
        {%- elif role in ('system', 'user') -%}""",
        )
        if _declares_in_place(render, source, candidate, shared_frame=True):
            return candidate
    candidate = _declaration_copy(source)
    if candidate is not None and _declares_in_place(render, source, candidate):
        return candidate
    return None


def _template_reads(source, variable):
    """Whether the template reads the variable; False where it cannot compile."""
    try:
        return variable in meta.find_undeclared_variables(_ENVIRONMENT.parse(source))
    except TemplateError:
        return False


def _thinking_end(render, source):
    """What the template writes from the end of a reply's reasoning through its
    </think>, or None."""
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
    end = rendered.find(THINK_END, start) if start >= 0 else -1
    if end < 0:
        return None
    return rendered[start + len(reasoning) : end + len(THINK_END)]


def _needs_tool_call_id(render, source):
    """Whether the template raises on a tool's result without a tool_call_id."""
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
    """Whether the template renders two text parts otherwise than joined."""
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


# Leading system messages are already merged, as request preparation does.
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
# A tool the top-level tools do not hold.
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
# The turns before and after a later declaration.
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


# What must share one generation prompt, each by what a refusal calls it.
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


def _reasoning(render, source, efforts):
    """Whether a request without an effort thinks, the efforts that render
    differently and the default among them, whether none is a level or switch of
    the template's own, and the one each effort renders as."""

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
            name = next(
                effort
                for effort in group
                if (
                    effort in efforts
                    if efforts
                    else REASONING_EFFORT_ALIASES.get(effort) not in group
                )
            )
            names |= dict.fromkeys(group, name)
    efforts = list(dict.fromkeys(names.values()))
    default, none = rendered(None), rendered("none")
    # Where the template has no none, it is served as the least effort.
    least = names.get(groups.get(none, [None])[0])
    if least is not None:
        names["none"] = least
    return {
        "thinks": default != none or least is not None,
        "efforts": efforts,
        "default": names.get(groups.get(default, [None])[0]),
        "off": least is None,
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
    """What add_generation_prompt appends under these options, with its tokens;
    None unless every probe conversation gains the same text."""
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
    """Whether ordinary conversations render byte-identically and the canaries
    in place, wherever the original renders them."""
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


def _declares_in_place(render, source, candidate, *, shared_frame=False):
    """Whether a declaration canary renders as the conversation without it plus
    the top-level declaration, where the turns before it stay a prefix."""
    for options in _OPTIONS:
        declaration = _declaration(render, source, options, shared_frame)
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


def _declaration(render, source, options, shared_frame=False):
    """The text _DECLARED adds ahead of a question at the top level, or None."""
    options = {**options, "add_generation_prompt": False}
    bare = _outcome(
        render, source, [_ASK], {k: v for k, v in options.items() if k != "tools"}
    )
    headed = _outcome(render, source, [_ASK], {**options, "tools": _DECLARED})
    if shared_frame and isinstance(bare, str) and isinstance(headed, str):
        # Require the same effort, closing delimiter and subsequent messages.
        prefix, end, rest = bare.partition("<|im_end|>\n")
        if (
            not end
            or not headed.startswith(prefix + "\n\n")
            or not headed.endswith(end + rest)
        ):
            return None
        block = headed[len(prefix) + 2 : -len(end + rest)]
        if _DECLARED[0]["function"]["name"] not in block:
            return None
        return "<|im_start|>system\n" + block + end
    if not (
        isinstance(bare, str) and isinstance(headed, str) and headed.endswith(bare)
    ):
        return None
    text = headed[: len(headed) - len(bare)]
    return text if _DECLARED[0]["function"]["name"] in text else None


def _system_block(render, source):
    """The template's text around a system message's content; None where it
    writes anything, such as a BOS token, before it."""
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
    # Jinja lexes CRLF and CR as LF.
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
    # The template's own block around the trimmed content.
    later = (
        f"{{{{- {_literal(prefix)} + ({variable}.content|trim) + "
        f"{_literal(suffix)} -}}}}"
    )
    if original == REJECTS:
        # The template's guard on the raise still applies.
        replacement = later
    else:
        # Ahead of the condition that skipped the message; the leading ones are
        # merged, so any after the first is a later one.
        text = source[start:end]
        head = _STATEMENT_HEAD.match(text).group()
        replacement = (
            f"{head}if not loop.first and {variable}.role == 'system' %}}"
            f"{later}{head}el{text[len(head) :]}"
        )
    return source[:start] + replacement + source[end:]


def _declaration_copy(source):
    """The template with its one block that declares tools also at the start of
    its one message loop, for a system message's own tools; None without both."""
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


class _Generation(Extension):
    """transformers' ``{% generation %}`` block, parsed as a plain scope."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


class _TagNumbers(Extension):
    """Numbers each parsed node by the tag it starts in, so that
    ``_tag_spans(source)[node.lineno]`` is where it was written."""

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
    """Where each expression and statement tag is, in Jinja's lexing order."""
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
    """The raise_exception calls in the loop's branches for system messages."""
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
