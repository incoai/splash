"""The chat format of each model family Splash serves (install/families.py):
how its model frames reasoning and lays out tool calls, which the server
reads its output by and constrains it to, and the tokens it shares with the
engine and the tokenizer.

The vocabulary and stop tokens come from the engine's Ready; a format names
the texts its tokenizer encodes as those stop tokens, and the tokens it must
encode the template's tags as, which startup checks
(constraints.validate_tokenizer, check_capabilities). It also holds the
reasoning efforts that requests, templates and the CLI name. It imports only
the standard library, as the installer reads it through families.py and the
launcher through serve_options."""

import json
from dataclasses import dataclass

# The tags Qwen's and Flint's templates frame reasoning and calls with, each
# one token of their tokenizers: a think block, and a call's opening and
# close. Another format states its own (ChatFormat.think_open, think_close).
THINK_START = "<think>"
THINK_END = "</think>"
# The tags Qwen's and Flint's templates open and close each call with, each one
# token of their tokenizers.
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
# The token DeepSeek's DSML opens each of its tags with, after their < or </.
DSML = "｜DSML｜"
# The placeholder DeepSeek's template writes for an image.
DEEPSEEK_IMAGE = "<｜deepseek_image｜>"
# The reasoning efforts a request, --reasoning-effort or
# --default-reasoning-effort may name, least first.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True, kw_only=True)
class ToolCallSyntax:
    """How a family's chat template lays a tool call out between call_tag
    and call_close: name_open, the function's name and name_close, then its
    arguments. Arguments of the "tags" kind are each argument, then
    arguments_close; an argument is key_open, its name and key_close, then
    value_open, its value and value_close. Arguments of the "json" kind are
    one JSON object of the function's name and its arguments under the keys
    the syntax states, {json_name_key: NAME, json_arguments_key: ARGUMENTS},
    as the call's whole text before call_close, after the header that names
    the function (name_close ends it). A template that writes a turn's calls
    in one block (DSML's) sets them between calls_open and calls_close, each
    followed by call_end. Grammars write calls that way (tool_schema.py), and
    the projector reads them that way (output.py); a syntax that lays a call
    out otherwise is refused where it is defined."""

    name_open: str
    name_close: str
    key_open: str
    key_close: str
    value_open: str
    value_close: str
    arguments_close: str
    # Whether each of its tags is a token of the family's tokenizer, as
    # call_tag and call_close are where present, which grammars then write as
    # that token; otherwise they write the tags as text.
    tags_are_tokens: bool
    # The tags a call opens and closes with (empty where name/arguments tags
    # frame the call, as DSML's invoke does).
    call_tag: str = TOOL_CALL_OPEN
    call_close: str = TOOL_CALL_CLOSE
    # The token every call's opening holds, which text outside calls cannot
    # spell: the format's call_open_id. Defaults to call_tag when unset.
    marker: str = ""
    # How its arguments are laid out: "tags" or "json".
    arguments: str = "tags"
    # A "json" call's object keys: its function's name's and its arguments'
    # (json_prefix); a "tags" call has none.
    json_name_key: str | None = None
    json_arguments_key: str | None = None
    # The key close before a value the template writes as JSON where it marks
    # such values apart from text, as DSML's string="false" does; key_close
    # is then the close before a text. None where it does not mark them.
    json_key_close: str | None = None
    # What the template writes as the arguments of a call that has none,
    # where that is not nothing (DSML's empty line), which grammars let come
    # before any call's arguments' close.
    empty_arguments: str = ""
    calls_open: str = ""
    calls_close: str = ""
    call_end: str = ""
    # What sets a function's namespace apart from its name where the template
    # reads one from the name, as DeepSeek's reads the text before a name's
    # first "::" (refuses_name). None where it reads none.
    namespace_separator: str | None = None

    def __post_init__(self):
        """A call's name ends at a tag after it (name_end). A "json" call
        names its function in a header before its object, which name_close
        ends, and states its object's keys; a "tags" call states none."""
        if not self.marker:
            object.__setattr__(self, "marker", self.call_tag)
        if self.arguments not in ("tags", "json"):
            raise ValueError(f"a call's arguments are tags or json: {self.arguments!r}")
        if not (self.name_close or self.key_open):
            raise ValueError("a call's name ends at a tag (name_close or key_open)")
        keys = (self.json_name_key, self.json_arguments_key)
        if self.arguments == "json" and not (self.name_close and all(keys)):
            raise ValueError(
                "a json call's header ends at name_close, and the call states "
                "its object's keys (json_name_key, json_arguments_key)"
            )
        if self.arguments == "tags" and any(key is not None for key in keys):
            raise ValueError("a tags call has no object keys")

    @property
    def call_tags(self):
        """The tags around each call, or empty where none wrap the call."""
        return (self.call_tag, self.call_close) if self.call_tag else ()

    @property
    def call_open(self):
        """The text a call opens with, up to its function's name."""
        return self.call_tag + self.name_open

    def function_opening(self, name):
        """What follows call_tag in a call of tool `name`, up to its
        arguments."""
        return f"{self.name_open}{name}{self.name_close}"

    def json_prefix(self, name):
        """What a call of the "json" kind writes of tool `name` before its
        arguments, as the template writes it: its object's name under its
        key, then its arguments' key, compact, as the template's tojson
        writes them, their characters unescaped."""
        name_key, name, arguments_key = (
            json.dumps(text, ensure_ascii=False, separators=(",", ":"))
            for text in (self.json_name_key, name, self.json_arguments_key)
        )
        return "{" + name_key + ":" + name + "," + arguments_key + ":"

    def opening(self, name):
        """The text a turn's first call opens with when it calls tool `name`,
        up to its arguments."""
        return self.calls_open + self.call_tag + self.function_opening(name)

    def refuses_name(self, name):
        """Whether the template refuses a function's `name`, which it writes
        in the function's declaration and in each of its calls: where it
        reads a namespace from the name, one that holds namespace_separator
        more than once, since what follows the namespace must not hold it."""
        separator = self.namespace_separator
        return separator is not None and name.count(separator) > 1

    @property
    def name_end(self):
        """The character a function's name ends at: the first of name_close,
        or where it has none, of the tags that follow the name, each of which
        opens with it."""
        return (self.name_close or self.key_open)[0]

    @property
    def argument_tags(self):
        """The tags that may follow an argument: the next one's opening, the
        arguments' close without the space its layout sets around it, and
        the call's close a model may write without the arguments'."""
        return tuple(
            tag
            for tag in (self.key_open, self.arguments_close.strip(), self.call_close)
            if tag
        )

    @property
    def block_tags(self):
        """The tags around a block of calls as text outside calls holds them:
        its opening with the space the template sets before it, which frames
        the calls as the space after them does, or without it, and its
        close."""
        if not self.calls_open:
            return ()
        return (
            self.calls_open.rstrip(),
            self.calls_open.strip(),
            self.calls_close.strip(),
        )

    @property
    def key_closes(self):
        """Where a parameter's name ends: at its key close, before a text or,
        where the template marks values written as JSON, before one."""
        return tuple(close for close in (self.key_close, self.json_key_close) if close)

    @property
    def value_ends(self):
        """Where a value ends: at its close where a tag that may follow an
        argument follows it, so a value may hold the tags in any other
        order."""
        return tuple(self.value_close + tag for tag in self.argument_tags)


# Qwen3-Coder's XML, as Qwen's templates lay a call out: a tag around the
# function and around each parameter, on lines of their own.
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
# GLM-4.7's argument tags, as Flint's template lays a call out: the function's
# name right after TOOL_CALL_OPEN, then a key tag and a value tag for each
# argument, with nothing between the tags, each tag one token.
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
# Inkling 2's, as its template lays a call out: the model's message named for
# the function, <|message_model|>NAME<|content_invoke_tool_json|>, then the
# call as one JSON object, {"name":NAME,"args":{...}} with its keys sorted,
# closed by <|end_message|>, each tag a token.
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
# DeepSeek-V4.1's DSML: a turn's calls in one block after its text, an invoke
# tag around each call, the name in its attribute, and a parameter tag around
# each argument whose string attribute says whether the value is text or JSON.
# Each tag opens with < or </ and DSML, one token; the rest is text. The
# template reads a name's text before its first :: as a namespace.
DEEPSEEK_DSML = ToolCallSyntax(
    name_open=f'<{DSML} invoke name="',
    name_close='">\n',
    key_open=f'<{DSML} parameter name="',
    key_close='" string="true">',
    value_open="",
    value_close=f"</{DSML} parameter>\n",
    arguments_close=f"</{DSML} invoke>",
    tags_are_tokens=False,
    call_tag="",
    call_close="",
    marker=DSML,
    json_key_close='" string="false">',
    empty_arguments="\n",
    calls_open=f"\n\n<{DSML} calls>\n",
    calls_close=f"</{DSML} calls>",
    call_end="\n",
    namespace_separator="::",
)


@dataclass(frozen=True, kw_only=True)
class ChatFormat:
    """What the server reads, writes and checks in a family's tokens: the
    blocks its model writes, each a kind's opening, then its text, then its
    close (the reasoning, the answer's text where the format frames it, a
    tool call in call_syntax's layout), and the tokens that end a turn."""

    # The texts its tokenizer encodes as the engine's stop tokens (Ready's
    # stop_token_ids), one token each; the tokenizer's EOS is one of them.
    stop_tokens: tuple[str, ...]
    # The text that opens a reasoning block and the one that closes it.
    think_open: str = THINK_START
    think_close: str = THINK_END
    # The token of think_close.
    think_end_id: int
    # The tokens of think_open where the model opens its reasoning itself, as
    # a template without a thinking switch leaves it to (Flint's); none where
    # the generation prompt opens it, as Qwen's and DeepSeek's do by the
    # request's reasoning effort.
    think_start_ids: tuple[int, ...]
    # Whether the model may open a reasoning block again after text, where
    # reasoning starts again; otherwise only the output's start reasons, and
    # think_open after text is text.
    reasoning_returns: bool = False
    # The texts that open a block of the answer's text, each closed by
    # text_close, which the answer's text leaves out; none for a format whose
    # answer is the text outside other blocks. The first opens an answer.
    text_frames: tuple[str, ...] = ()
    text_close: str | None = None
    # The token of its call syntax's marker (call_syntax.marker), which each
    # call's opening holds.
    call_open_id: int
    # The layout of a call.
    call_syntax: ToolCallSyntax
    # Whether a request's reasoning effort or enable_thinking reaches the
    # model: the generation prompt opens the reasoning or leaves it out
    # (Qwen's, DeepSeek's), or the template tells the model the effort
    # (Inkling 2's). A model told nothing decides each turn, whatever the
    # request says (Flint's). Whether the effort turns the reasoning on and
    # off is prompt_switches_reasoning.
    reasoning_switch: bool
    # Whether a call's opening also ends the reasoning where a call may
    # follow. A Qwen model may call a tool in the think block its generation
    # prompt opened, without closing it; Flint's and DeepSeek's models close
    # their reasoning before they call one, so there a call's opening is
    # reasoning, as their own parsers read it.
    calls_end_reasoning: bool
    # Whether the model opens its own message: its template appends no
    # generation prompt, and a prompt ends with the last message's close.
    opens_own_message: bool = False
    # The added tokens the format's blocks are framed with where they are
    # special tokens, which decoding would leave out: the text holds each,
    # as it holds a tag that is not special. Never a stop token.
    visible_tags: tuple[str, ...] = ()
    # The template's special token after which prompt tokenization reuses a
    # cached prompt's tokens (tokenization.PromptTokenizer).
    message_boundary: str
    # The texts that open a message of a role outside a prompt's head, as the
    # template writes them, one for each role that follows it: the user's,
    # the assistant's and a tool result's. The head is the system or
    # developer messages and the tools a template renders at the prompt's
    # start, which other conversations of the same agent or app share,
    # however many blocks it renders them in; it ends where the first of
    # these begins (frontend._head_tokens).
    turn_openings: tuple[str, ...]
    # The template's placeholder for one image, one token, which the server
    # widens to the image's tokens; None for a template without one, or for a
    # family that serves text alone.
    image_pad: str | None
    # The placeholder the template writes for an image where it refuses any
    # message whose text holds it, as DeepSeek's does: a page or file an agent
    # read that quotes it would fail every later request of the conversation.
    # Startup requires the tokenizer to add it as a token
    # (constraints.validate_tokenizer), so that the quoting of a request's
    # text (tokenization.PromptTokenizer.quote) breaks it up there and the
    # template never finds it in a message. None where the template refuses
    # no such text.
    refused_placeholder: str | None = None

    def __post_init__(self):
        """A format frames its answer's text with a close or not at all, and
        each frame and the close is its visible tags alone (frame_tags),
        which a grammar writes as their tokens: a format whose frames hold
        other text is refused where it is defined, not left out of every
        grammar."""
        if bool(self.text_frames) != (self.text_close is not None):
            raise ValueError("a format that frames its answer's text closes it")
        for text in self.text_frames + ((self.text_close,) if self.text_frames else ()):
            self.frame_tags(text)

    def frame_tags(self, text):
        """The visible tags a text frame or close is, back to back, in order:
        each a token a grammar writes (tool_schema). Raises ValueError for a
        text that is anything else."""
        tags, at = [], 0
        while at < len(text):
            tag = next(
                (tag for tag in self.visible_tags if text.startswith(tag, at)), None
            )
            if tag is None:
                raise ValueError(
                    f"a text frame is the format's visible tags alone: {text!r}"
                )
            tags.append(tag)
            at += len(tag)
        if not tags:
            raise ValueError(
                "a text frame is the format's visible tags alone, one at least"
            )
        return tuple(tags)

    @property
    def tags(self):
        """The tags the server reads its model's output by, each of which a
        family's tokenizer may hold as one token: the reasoning's opening and
        close, a call's marker/tag and close, a call's other tags where they
        are tokens (call_syntax.tags_are_tokens) and the visible tags. Where
        the tokenizer holds one as a token, the server takes it only where the
        model wrote that token, and text that spells it is text
        (backend.CallbackStreamer), as a request's text that spells one is
        (tokenization.added_tokens)."""
        syntax = self.call_syntax
        tags = [
            self.think_open,
            self.think_close,
            syntax.marker,
            syntax.call_tag,
            syntax.call_close,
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
    def prompt_switches_reasoning(self):
        """Whether a request's effort turns the model's reasoning on and off:
        where it reaches the model through the generation prompt, which opens
        the reasoning or leaves it out (Qwen's, DeepSeek's). A model that opens
        its reasoning itself (think_start_ids) reasons as it decides, at most
        told the effort (Inkling 2's, which still reasons at none), and no
        generation starts in its reasoning, which a thinking budget caps."""
        return self.reasoning_switch and not self.think_start_ids

# The Qwen families' (Qwen3_8.hpp, Qwen3_6Moe.hpp, Qwen4Exp.hpp):
# <|endoftext|> and the turn end <|im_end|> as stop tokens, and a generation
# prompt that opens the think block when the request thinks.
QWEN = ChatFormat(
    stop_tokens=("<|endoftext|>", "<|im_end|>"),
    think_end_id=248069,
    think_start_ids=(),
    call_open_id=248058,
    call_syntax=QWEN_XML,
    reasoning_switch=True,
    calls_end_reasoning=True,
    message_boundary="<|im_end|>",
    # Qwen3.x's templates render a tool result in a user turn, Qwen4's in a
    # turn of its own.
    turn_openings=("<|im_start|>user", "<|im_start|>assistant", "<|im_start|>tool"),
    image_pad="<|image_pad|>",
)
# Flint's: <|end_of_text|> and the role tokens <|user|>, <|observation|> and
# <|developer|> as stop tokens, and a generation prompt, <|assistant|> alone,
# that leaves reasoning to the model. Every chat prompt ends with the
# assistant's role token.
FLINT = ChatFormat(
    stop_tokens=("<|end_of_text|>", "<|user|>", "<|observation|>", "<|developer|>"),
    think_end_id=150007,
    think_start_ids=(150006,),
    call_open_id=150010,
    call_syntax=GLM_ARGS,
    reasoning_switch=False,
    calls_end_reasoning=False,
    message_boundary="<|assistant|>",
    turn_openings=("<|user|>", "<|assistant|>", "<|observation|>"),
    image_pad=None,
)
# Inkling 2's (Inkling2Loop.hpp), as its template and its tokenizer_config's
# response_template lay a turn out: the model opens each of its messages
# itself, <|message_model|> then a content kind, its text and
# <|end_message|>, every tag a special token; reasoning (<|content_thinking|>)
# may come again after text, the answer's text is <|content_text|>, and a
# tool error or a text-invoked tool's text is the answer's too, and a call is
# INKLING2_JSON. A turn ends with <|content_model_end_sampling|>, its EOS. The
# template tells the model the request's effort in a system message (none
# renders 0).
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
    calls_end_reasoning=False,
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
    # Its template writes an image as <|content_image|><|unused_200054|>, the
    # placeholder one of the image's tokens, which preparation widens to all
    # of them (server/images.py prepare_inkling).
    image_pad="<|unused_200054|>",
)
# DeepSeek-V4.1-Flash's: the EOS <｜end▁of▁sentence｜> as the stop token, a
# generation prompt that opens the think block when the request thinks and
# closes it when it does not, calls in DSML, the assistant's role token before
# each of its turns, and a template that refuses its image placeholder in a
# message's text.
DEEPSEEK = ChatFormat(
    stop_tokens=("<｜end▁of▁sentence｜>",),
    think_end_id=128822,
    think_start_ids=(),
    call_open_id=128825,
    call_syntax=DEEPSEEK_DSML,
    reasoning_switch=True,
    calls_end_reasoning=False,
    message_boundary="<｜Assistant｜>",
    turn_openings=("<｜User｜>", "<｜Assistant｜>"),
    image_pad=DEEPSEEK_IMAGE,
    refused_placeholder=DEEPSEEK_IMAGE,
)
