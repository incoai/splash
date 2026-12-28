"""The chat format of each model family: how it frames reasoning and lays out tool
calls. Imports only the standard library, as the installer and the launcher read it."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType

# The tags of Qwen's and Flint's templates, each one token of their tokenizers.
THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
# Least first.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def named_effort(name):
    """The one of REASONING_EFFORTS that `name` names, or None. "off" is "none"."""
    if name == "off":
        return "none"
    return name if name in REASONING_EFFORTS else None


def known_effort(effort, known):
    """The least of `known`, a model's own efforts, that is no less than `effort`, or its
    greatest; `effort` itself where the model states none, or where it is no effort."""
    if not known or effort not in REASONING_EFFORTS:
        return effort
    enough = REASONING_EFFORTS[REASONING_EFFORTS.index(effort) :]
    return next((own for own in known if own in enough), known[-1])


# Escaped in this order, & first, and undone in reverse.
_ATTRIBUTE_ESCAPES = (
    ("&", "&amp;"),
    ('"', "&quot;"),
    ("'", "&#39;"),
    ("<", "&lt;"),
    (">", "&gt;"),
)


@dataclass(frozen=True, kw_only=True)
class ToolCallSyntax:
    """How a family's chat template lays out a tool call. "tags" arguments each have
    tags of their own; "json" arguments are one object that also names the function;
    "object" arguments are one object, with which a call that nothing closes ends."""

    name_open: str
    name_close: str
    key_open: str
    key_close: str
    value_open: str
    value_close: str
    arguments_close: str
    # Whether each of its tags is a token of the family's tokenizer, which grammars then write.
    tags_are_tokens: bool
    # The token of name_close where grammars cannot name it by its text.
    name_close_id: int | None = None
    call_tag: str = TOOL_CALL_OPEN
    call_close: str = TOOL_CALL_CLOSE
    arguments: str = "tags"
    # The keys of a "json" call's object: its function's name's and its arguments'.
    json_name_key: str | None = None
    json_arguments_key: str | None = None
    # The tags around the name where a "tags" call writes it again after name_close.
    # Reading takes this one first, unless the other is a declared tool's own name.
    invoke_open: str = ""
    invoke_close: str = ""
    # Whether the names inside its tags are attribute values, written escaped.
    attribute_names: bool = False
    # The tags of the block that holds a "tags" call's arguments, where the call is a
    # message: one to a name that is no declared tool's is a call only if the block opens.
    block_open: str = ""
    block_close: str = ""
    # Whether the model may omit the layout's space after the block's opening and a value's close.
    layout_space_optional: bool = False
    # Whether the template writes a namespace's function as NAMESPACE.NAME.
    namespaces: bool = False
    # The tags, each a token, around a turn's calls where the template writes them as one block.
    calls_open: str = ""
    calls_close: str = ""

    @property
    def call_open(self):
        """The text a call opens with, up to its function's name."""
        return self.call_tag + self.name_open

    def function_opening(self, name):
        """What follows call_tag in a call of tool `name`, up to its arguments."""
        opening = f"{self.name_open}{name}{self.name_close}{self.block_open}"
        if self.invoke_open:
            opening += self.invoke_open + self.escaped_name(name) + self.invoke_close
        return opening

    @property
    def header_close(self):
        """What must follow a function's name for the message to be a call, if anything."""
        if self.arguments == "object":
            return self.name_close
        if not self.block_open:
            return ""
        close = self.name_close + self.block_open
        return close.rstrip() if self.layout_space_optional else close

    def escaped_name(self, name):
        """A function's or an argument's name as the call's tags hold it."""
        if self.attribute_names:
            for character, escape in _ATTRIBUTE_ESCAPES:
                name = name.replace(character, escape)
        return name

    def read_name(self, text):
        """The name that the call's tags hold as `text`."""
        if self.attribute_names:
            for character, escape in reversed(_ATTRIBUTE_ESCAPES):
                text = text.replace(escape, character)
        return text

    def first_call_opening(self, name):
        """What a turn's first call of tool `name` writes up to its arguments."""
        return self.calls_open + self.call_tag + self.function_opening(name)

    def json_prefix(self, name):
        """A "json" call of tool `name` up to its arguments, as tojson writes it."""
        name_key, name, arguments_key = (
            json.dumps(text, ensure_ascii=False, separators=(",", ":"))
            for text in (self.json_name_key, name, self.json_arguments_key)
        )
        return "{" + name_key + ":" + name + "," + arguments_key + ":"

    @property
    def block_tags(self):
        """The tags around a block of calls, if any."""
        return (self.calls_open, self.calls_close) if self.calls_open else ()

    @cached_property
    def name_end(self):
        """The character a function's name ends at: the first of the tag that follows it."""
        return (self.name_close or self.key_open)[0]

    @cached_property
    def argument_tags(self):
        """The tags that may follow an argument. A model may write the call's close
        without the arguments' close."""
        return tuple(
            tag
            for tag in (self.key_open, self.arguments_close.strip(), self.call_close)
            if tag
        )

    @cached_property
    def value_closes(self):
        """A value's close as reading takes it, also without the layout's space where
        the model may leave that out."""
        closes = (self.value_close, self.value_close.rstrip())
        if self.layout_space_optional and closes[0] != closes[1]:
            return closes
        return closes[:1]

    @cached_property
    def value_ends(self):
        """Where a value ends: at its close only if a tag that may follow an argument
        comes next, so that a value may hold the tags in any other order, and with the
        message where the call is one."""
        ends = tuple(
            close + tag for close in self.value_closes for tag in self.argument_tags
        )
        return (*ends, self.call_close) if self.block_open else ends


# Qwen3-Coder's XML, which Qwen's templates write.
QWEN_XML = ToolCallSyntax(
    name_open="\n<function=",
    name_close=">\n",
    key_open="<parameter=",
    key_close=">",
    value_open="\n",
    value_close="\n</parameter>\n",
    arguments_close="</function>\n",
    tags_are_tokens=False,
)
# GLM-4.7's argument tags, which Flint's template writes with nothing between them.
GLM_ARGS = ToolCallSyntax(
    name_open="",
    name_close="",
    key_open="<arg_key>",
    key_close="</arg_key>",
    value_open="<arg_value>",
    value_close="</arg_value>",
    arguments_close="",
    tags_are_tokens=True,
)
# Inkling 2's: a message named for the function, then {"name":NAME,"args":{...}}, keys sorted.
INKLING2_JSON = ToolCallSyntax(
    name_open="",
    name_close="<|content_invoke_tool_json|>",
    key_open="",
    key_close="",
    value_open="",
    value_close="",
    arguments_close="",
    tags_are_tokens=True,
    call_tag="<|message_model|>",
    call_close="<|end_message|>",
    arguments="json",
    json_name_key="name",
    json_arguments_key="args",
)
# Mistral 5's: a name, then the arguments' object to the call's end.
TEKKEN_CALLS = ToolCallSyntax(
    name_open="",
    name_close="[ARGS]",
    name_close_id=32,
    key_open="",
    key_close="",
    value_open="",
    value_close="",
    arguments_close="",
    tags_are_tokens=True,
    call_tag="[TOOL_CALLS]",
    call_close="",
    arguments="object",
)
# Muse Glimmer's: a message to the function, whose block of text tags names it again.
MUSE_ATEM = ToolCallSyntax(
    name_open="assistant to=",
    name_close="<|message|>",
    key_open='<atem:parameter name="',
    key_close='">',
    value_open="",
    value_close="</atem:parameter>\n",
    arguments_close="</atem:invoke>\n",
    tags_are_tokens=False,
    call_tag="<|start|>",
    call_close="<|eom|>",
    invoke_open='<atem:invoke name="',
    invoke_close='">\n',
    attribute_names=True,
    block_open="<atem:function_calls>\n",
    block_close="</atem:function_calls>",
    layout_space_optional=True,
    namespaces=True,
)


@dataclass(frozen=True, kw_only=True)
class ChatFormat:
    """What the server reads, writes and checks in the tokens of a family's turns."""

    # The texts of the engine's stop tokens, one token each; the tokenizer's EOS is one of them.
    stop_tokens: tuple[str, ...]
    think_open: str = THINK_START
    think_close: str = THINK_END
    think_end_id: int
    # The tokens of think_open where the model opens its reasoning itself; none where
    # the generation prompt opens it, or where think_open holds text between its tags.
    think_start_ids: tuple[int, ...]
    # The tokens of think_open where it is a header that names its recipient: the recipient is
    # the token before the last, and the last closes every header. None for other formats.
    think_header_ids: tuple[int, ...] = ()
    # Whether the model may reason again after text; otherwise think_open after text is text.
    reasoning_returns: bool = False
    # The least thinking budget. A model that never answers without a block of reasoning
    # writes its reasoning as the answer where it may open none.
    least_budget: int = 0
    # What opens each block of the answer's text, the answer's own first; none where the
    # answer is the text outside other blocks.
    text_frames: tuple[str, ...] = ()
    text_close: str | None = None
    # The text frame, not the first, for text before and between a turn's calls, where a
    # message in the answer's frame would end the turn; else None.
    interim_frame: str | None = None
    # What sets two messages' texts apart in the text a client reads; empty if nothing does.
    text_break: str = ""
    # What the generation prompt writes of the model's first message, which each frame
    # and a call's opening start with; empty where it writes a whole opening or none.
    prompt_opens: str = ""
    # Whether a message closes only where another follows, as the stop token closes the last.
    stop_closes: bool = False
    call_open_id: int
    call_syntax: ToolCallSyntax
    # Whether clients keep only nine letters and digits of its calls' ids, which then begin
    # with the call's number in the turn.
    short_call_ids: bool = False
    # Whether a turn's tool results stand in the order of its calls, as nothing else in them
    # tells whose they are.
    results_by_call: bool = False
    # Whether a request's reasoning effort or enable_thinking reaches the model.
    reasoning_switch: bool
    # The efforts the model knows, least first, which every other is served as (known_effort)
    # whatever the template takes; empty where that is the template's to say.
    efforts: tuple[str, ...] = ()
    # The file here whose chat template serves every model of the family; None where each
    # model's own does.
    template_file: str | None = None
    # Whether a call may open inside the reasoning, which then goes on after it;
    # otherwise a call's opening there is reasoning text.
    calls_in_reasoning: bool
    # Whether the template appends no generation prompt, so that the model opens its own message.
    opens_own_message: bool = False
    # The special tokens around the format's blocks, which decoding must keep. Never a stop token.
    visible_tags: tuple[str, ...] = ()
    # The template's special token up to which a cached prompt's tokens can be reused.
    message_boundary: str
    # Literals that the template would rewrite although they are no tokens, so they are quoted.
    quote_literals: tuple[str, ...] = ()
    # What opens a message of a role outside a prompt's head: the user's, the assistant's and a tool
    # result's. The head, the system messages and tools, ends where the first of these begins.
    turn_openings: tuple[str, ...]
    # What may close the message before the assistant's, where nothing opens the assistant's own.
    turn_follows: tuple[str, ...] = ()
    # The placeholder token for one image, widened to the image's tokens; None without images.
    image_pad: str | None
    # The tokens the server sets around an image; empty where the template writes its own.
    image_open: str = ""
    image_close: str = ""
    # The token between two rows of an image's, for a tower whose images have row breaks.
    image_break: str = ""
    # The placeholder token for one video, widened to its temporal groups, each after
    # its time in seconds. None, and the rest empty, for a format without video.
    video_pad: str | None = None
    video_open: str = ""
    video_separator: str = ""
    video_close: str = ""
    video_timestamp: str = ""
    # The template's own names, by the server's, of an effort it rejects, a variable or THINK_END.
    template_names: Mapping[str, str] = field(default=MappingProxyType({}), hash=False)
    # The same format with its control tokens spelled otherwise (with_tokenizer_chat_format).
    spellings: tuple["ChatFormat", ...] = ()

    @property
    def template(self):
        """The source of template_file, or None."""
        if self.template_file is None:
            return None
        return Path(__file__).with_name(self.template_file).read_text()

    @property
    def call_mark(self):
        """What follows only a call's tag, or the tag itself where it opens nothing else."""
        call = self.call_syntax
        if self.think_open.startswith(call.call_tag):
            return call.name_close + call.block_open
        return call.call_tag

    @property
    def frames(self):
        return self.text_frames + ((self.think_open,) if self.text_frames else ())

    @property
    def header_tag(self):
        """The tag after which a message's header is text, up to the next tag; None where frames are
        tags alone. No client receives that text, and no stop string is searched for in it."""
        parts = {part for frame in self.frames for part in self.tag_parts(frame)}
        return None if parts <= set(self.visible_tags) else self.call_syntax.call_tag

    def call_is_frame(self, name):
        """Whether a call of tool `name` would read as one of the format's frames, so
        that no request may offer such a tool."""
        syntax = self.call_syntax
        opening = syntax.call_tag + syntax.function_opening(name)
        return any(opening.startswith(frame) for frame in self.frames)

    def tag_parts(self, text):
        """`text` of the template as its visible tags and the text between them, in order."""
        parts, at, start = [], 0, 0
        while at < len(text):
            tag = next(
                (tag for tag in self.visible_tags if text.startswith(tag, at)), None
            )
            if tag is None:
                at += 1
                continue
            parts += [text[start:at], tag] if start < at else [tag]
            at = start = at + len(tag)
        return tuple(parts + ([text[start:]] if start < len(text) else []))

    @property
    def tags(self):
        """The tags the server reads the model's output by. One that is a token of the tokenizer
        counts only where the model wrote that token: text that spells it is text."""
        syntax = self.call_syntax
        tags = [
            self.think_open,
            self.think_close,
            syntax.call_tag,
            syntax.call_close,
            *syntax.block_tags,
            *self.visible_tags,
        ]
        if syntax.tags_are_tokens:
            tags += [
                syntax.name_open,
                syntax.name_close,
                syntax.key_open,
                syntax.key_close,
                syntax.value_open,
                syntax.value_close,
                syntax.arguments_close,
            ]
        return tuple(dict.fromkeys(tag for tag in tags if tag))

    @property
    def implied_closes(self):
        """The close that the template writes between two tags the model may write in a row."""
        if not self.calls_in_reasoning:
            return {}
        return {(self.think_open, self.call_syntax.call_tag): self.think_close}

    @property
    def opens_own_reasoning(self):
        """Whether the model opens its reasoning itself, rather than the generation prompt."""
        return bool(self.think_start_ids) or self.reasoning_returns

    @property
    def prompt_switches_reasoning(self):
        """Whether a request's effort turns the reasoning on and off by the prompt."""
        return self.reasoning_switch and not self.opens_own_reasoning

    @property
    def budget_start_ids(self):
        """The tokens by which a thinking budget finds reasoning that the model opens itself."""
        return self.think_start_ids or self.think_header_ids


# The Qwen families'. The generation prompt opens the think block when the request thinks.
QWEN = ChatFormat(
    stop_tokens=("<|endoftext|>", "<|im_end|>"),
    think_end_id=248069,
    think_start_ids=(),
    call_open_id=248058,
    call_syntax=QWEN_XML,
    reasoning_switch=True,
    calls_in_reasoning=True,
    message_boundary="<|im_end|>",
    # Qwen3.x's templates render a tool result in a user turn, Qwen4's in a turn of its own.
    turn_openings=("<|im_start|>user", "<|im_start|>assistant", "<|im_start|>tool"),
    image_pad="<|image_pad|>",
)
# Flint's. The generation prompt is <|assistant|> alone and leaves reasoning to the model.
FLINT = ChatFormat(
    stop_tokens=("<|end_of_text|>", "<|user|>", "<|observation|>", "<|developer|>"),
    think_end_id=150007,
    think_start_ids=(150006,),
    call_open_id=150010,
    call_syntax=GLM_ARGS,
    reasoning_switch=False,
    calls_in_reasoning=False,
    message_boundary="<|assistant|>",
    turn_openings=("<|user|>", "<|assistant|>", "<|observation|>"),
    image_pad=None,
)
# Inkling 2's. The model opens each message with <|message_model|> and a content kind, and
# may write a name between the two. Its template tells the model the request's effort.
INKLING2 = ChatFormat(
    stop_tokens=("<|content_model_end_sampling|>",),
    think_open="<|message_model|><|content_thinking|>",
    think_close="<|end_message|>",
    think_end_id=200010,
    think_start_ids=(200001, 200008),
    reasoning_returns=True,
    text_frames=(
        "<|message_model|><|content_text|>",
        "<|message_model|><|content_tool_error|>",
        "<|message_model|><|content_invoke_tool_text|>",
    ),
    text_close="<|end_message|>",
    call_open_id=200001,
    call_syntax=INKLING2_JSON,
    reasoning_switch=True,
    calls_in_reasoning=False,
    opens_own_message=True,
    visible_tags=(
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|content_tool_error|>",
        "<|content_invoke_tool_text|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
    ),
    message_boundary="<|end_message|>",
    turn_openings=("<|message_user|>", "<|message_model|>", "<|message_tool|>"),
    # The template writes an image as <|content_image|> and this placeholder.
    image_pad="<|unused_200054|>",
)
# Muse Glimmer's. Each message is <|start|>assistant to=RECIPIENT<|message|> and its text: self is
# reasoning, user the answer, commentary the text beside calls, and any other recipient a tool.
MUSE_GLIMMER = ChatFormat(
    stop_tokens=("<|end_of_text|>", "<|eot|>"),
    think_open="<|start|>assistant to=self<|message|>",
    think_close="<|eom|>",
    think_end_id=200007,
    think_start_ids=(),
    # <|start|>, "assistant", " to", "=self", <|message|>.
    think_header_ids=(200022, 140680, 328, 19669, 200023),
    reasoning_returns=True,
    text_frames=(
        "<|start|>assistant to=user<|message|>",
        "<|start|>assistant to=commentary<|message|>",
    ),
    text_close="<|eom|>",
    interim_frame="<|start|>assistant to=commentary<|message|>",
    text_break="\n\n",
    prompt_opens="<|start|>assistant",
    stop_closes=True,
    call_open_id=200022,
    call_syntax=MUSE_ATEM,
    reasoning_switch=True,
    calls_in_reasoning=False,
    visible_tags=("<|start|>", "<|message|>", "<|eom|>"),
    message_boundary="<|eot|>",
    quote_literals=("<|", "<image>", "<video>"),
    turn_openings=("<|start|>user", "<|start|>assistant", "<|start|>tool"),
    # The template writes an image as <|patch|> alone and a video as <|video|> alone;
    # the server adds the tokens around them.
    image_pad="<|patch|>",
    image_open="<|image_start|>",
    image_close="<|image_end|>",
    video_pad="<|video|>",
    video_open="<|vid_start|>",
    video_separator="<|vid_frame_separator|>",
    video_close="<|vid_end|>",
    video_timestamp="Time: {timestamp:.1f}s",
)
# Mistral 5's. A turn is bare text with an optional block of reasoning before it, and calls
# after it. The model opens the reasoning, and a call may end it.
NEMOCHONK = ChatFormat(
    stop_tokens=("</s>",),
    think_open="[THINK]",
    think_close="[/THINK]",
    think_end_id=35,
    think_start_ids=(34,),
    least_budget=1,
    call_open_id=9,
    call_syntax=TEKKEN_CALLS,
    short_call_ids=True,
    results_by_call=True,
    reasoning_switch=True,
    efforts=("low", "high", "max"),
    template_file="nemochonk.jinja",
    calls_in_reasoning=True,
    opens_own_message=True,
    message_boundary="</s>",
    turn_openings=("[INST]", "[TOOL_RESULTS]"),
    turn_follows=("[/INST]", "[/TOOL_RESULTS]", "[/SYSTEM_PROMPT]"),
    image_pad="[IMG]",
    image_close="[IMG_END]",
    image_break="[IMG_BREAK]",
)


def _hy4(suffix, efforts, spellings=()):
    """Hy4-flash's, whose control tokens all end in `suffix`. The generation prompt opens the
    reasoning, or closes it at once, and a turn's calls are one block."""
    stop = f"<｜hy_end:{suffix}｜>"
    think_close = f"</think:{suffix}>"
    return ChatFormat(
        stop_tokens=(stop,),
        think_open=f"<think:{suffix}>",
        think_close=think_close,
        think_end_id=120030,
        think_start_ids=(),
        call_open_id=120033,
        call_syntax=ToolCallSyntax(
            name_open="",
            name_close="",
            key_open=f"<arg_key:{suffix}>",
            key_close=f"</arg_key:{suffix}>",
            value_open=f"<arg_value:{suffix}>",
            value_close=f"</arg_value:{suffix}>",
            arguments_close="",
            tags_are_tokens=True,
            call_tag=f"<tool_call:{suffix}>",
            call_close=f"</tool_call:{suffix}>",
            calls_open=f"<tool_calls:{suffix}>",
            calls_close=f"</tool_calls:{suffix}>",
        ),
        reasoning_switch=True,
        efforts=efforts,
        calls_in_reasoning=False,
        message_boundary=stop,
        turn_openings=tuple(
            f"<｜hy_start:{suffix}｜>{role}" for role in ("user", "assistant", "tool")
        ),
        image_pad=f"<｜hy_image▁pad:{suffix}｜>",
        template_names=MappingProxyType(
            {
                "none": "no_think",
                "preserve_thinking": "preserved_thinking",
                THINK_END: think_close,
            }
        ),
        spellings=spellings,
    )


# The open-source export's template knows no low.
HY4_OPENSOURCE = _hy4("opensource", ("none", "high", "max"))
HY4 = _hy4("6124c78e", ("none", "low", "high", "max"), spellings=(HY4_OPENSOURCE,))


def with_tokenizer_chat_format(chat_format, tokenizer):
    """chat_format, or the one of its spellings whose think_close `tokenizer` holds."""
    for spelling in chat_format.spellings:
        if tokenizer.get_vocab().get(spelling.think_close) == spelling.think_end_id:
            return spelling
    return chat_format
