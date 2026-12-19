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

import copy
import json
from dataclasses import dataclass, replace

# The tags Qwen's and Flint's templates frame reasoning and calls with, each
# one token of their tokenizers: a think block, and a call's opening and
# close. Another format states its own (ChatFormat.think_open, think_close),
# as Muse Glimmer's frames them as messages of its own (GLIMMER, ATEM).
THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
# The reasoning efforts a request, --reasoning-effort or
# --default-reasoning-effort may name, least first.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def named_effort(name):
    """The one of the REASONING_EFFORTS that a request or the CLI names by
    `name`, None where it names no effort. "off" is "none": Qwen4's template names
    it so, and SGLang takes it."""
    if name == "off":
        return "none"
    return name if name in REASONING_EFFORTS else None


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
    the function (name_close ends it). A name_close may hold the name again,
    as {name} (Muse Glimmer's addresses its message to the function, then
    invokes it by name). Grammars write calls that way (tool_schema.py), and
    the projector reads them that way (output.py); a syntax that lays a call
    out otherwise is refused where it is defined."""

    name_open: str
    # Where it holds {name}, the function's name again.
    name_close: str
    key_open: str
    key_close: str
    value_open: str
    value_close: str
    arguments_close: str
    # Whether each of its tags is a token of the family's tokenizer, as
    # call_tag and call_close are in Qwen's, Flint's and Inkling 2's, which
    # grammars then write as that token; otherwise they write the tags as
    # text, but for the tokens of `tokens` they hold.
    tags_are_tokens: bool
    # The tags a call opens and closes with.
    call_tag: str = TOOL_CALL_OPEN
    call_close: str = TOOL_CALL_CLOSE
    # How its arguments are laid out: "tags" or "json".
    arguments: str = "tags"
    # A "json" call's object keys: its function's name's and its arguments'
    # (json_prefix); a "tags" call has none.
    json_name_key: str | None = None
    json_arguments_key: str | None = None
    # The tokens of the family's tokenizer that its text tags hold, which
    # grammars write as those tokens, as the model writes them.
    tokens: tuple[str, ...] = (TOOL_CALL_OPEN, TOOL_CALL_CLOSE)

    def __post_init__(self):
        """A call's name ends at a tag after it (name_end). A "json" call
        names its function in a header before its object, which name_close
        ends, and states its object's keys; a "tags" call states none."""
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
    def call_open(self):
        """The text a call opens with, up to its function's name."""
        return self.call_tag + self.name_open

    @property
    def header_token(self):
        """The token a call's header closes with where name_close opens with
        one of `tokens` (Muse Glimmer's <|message|>), which only the model's
        own token of it closes; None for the others."""
        return next(
            (token for token in self.tokens if self.name_close.startswith(token)),
            None,
        )

    def function_opening(self, name):
        """What follows call_tag in a call of tool `name`, up to its
        arguments."""
        return self.name_open + name + self.name_close.replace("{name}", name)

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
# Muse Glimmer's ATEM markup, as its template lays a call out: a message of
# the assistant's addressed to the function, whose body invokes it by name,
# each parameter a tag around its text, on lines of their own. Its message
# tags (<|start|>, <|message|>) are tokens, its markup text.
ATEM = ToolCallSyntax(
    call_tag="<|start|>assistant to=",
    name_open="",
    name_close='<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n',
    key_open='<atem:parameter name="',
    key_close='">',
    value_open="",
    value_close="</atem:parameter>\n",
    arguments_close="</atem:invoke>\n",
    call_close="</atem:function_calls>",
    tags_are_tokens=False,
    tokens=("<|start|>", "<|message|>"),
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
    # the generation prompt opens it, as Qwen's do by the request's reasoning
    # effort.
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
    # The token of call_syntax.call_tag where that is one token (Qwen's,
    # Flint's and Inkling 2's), which can end the reasoning
    # (calls_end_reasoning); None where it is not (Muse Glimmer's).
    call_open_id: int | None
    # The layout of a call.
    call_syntax: ToolCallSyntax
    # Whether a request's reasoning effort or enable_thinking reaches the
    # model: the generation prompt opens the reasoning or leaves it out
    # (Qwen's), or the template tells the model the effort (Inkling 2's) or
    # how hard to reason (Muse Glimmer's reasoning_strengths). A model told
    # nothing decides each turn, whatever the request says (Flint's). Whether
    # the effort turns the reasoning on and off is prompt_switches_reasoning.
    reasoning_switch: bool
    # Whether a call's opening also ends the reasoning where a call may
    # follow. A Qwen model may call a tool in the think block its generation
    # prompt opened, without closing it; a model that opens its reasoning
    # itself closes it before it calls one, so there a call's opening is
    # reasoning, as Flint's own parser reads it.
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
    # widens to the image's tokens; None for a template without one.
    image_pad: str | None
    # The headers that open the answer, which the server drops (Muse
    # Glimmer's message to the user); none for the others.
    answer_opens: tuple[str, ...] = ()
    # The header of the message text before a call opens with, where the
    # format's template renders it otherwise than the answer does (Muse
    # Glimmer 1.5's commentary, which its template reads before or between
    # its calls); the answer's own header where empty.
    pre_call_open: str = ""
    # The end of the generation prompt that the model's first message
    # continues and each later one repeats (Muse Glimmer's
    # <|start|>assistant): the server reads the output as following it, so
    # that every message opens alike, and a grammar's first message leaves
    # it out. "" where nothing repeats it.
    output_prefix: str = ""
    # The fields its template reads from every tool's function without
    # checking for them (Muse Glimmer's description and parameters, which it
    # writes as JSON), each with the value a tool that leaves it out is
    # declared with; none where the template checks.
    function_defaults: tuple[tuple[str, object], ...] = ()
    # How hard a model that opens its reasoning itself reasons, where its
    # template reads that as a strength, written as its reasoning_kwarg
    # (Muse Glimmer's: low, medium, high or xhigh, written into its system
    # message): the strength each request effort renders, and the template's
    # own where a request names none. None turns no reasoning off there, so
    # it renders the least; the model still decides each turn whether to
    # reason. Empty where efforts reach the template as enable_thinking and
    # reasoning_effort alone.
    reasoning_strengths: tuple[tuple[str, str], ...] = ()
    default_strength: str | None = None
    # The template variable a request's reasoning strength is written as
    # (strength_options): Muse Glimmer 1.0's template reads reasoning_strength,
    # and 1.5's reasoning_effort, which its template maps to the strength
    # itself.
    reasoning_kwarg: str = "reasoning_strength"
    # The content part type its template writes image_pad for: the request's
    # own image_url (Qwen's template reads it), or "image", the type an
    # image_url part takes for a template that reads only that (Muse
    # Glimmer's).
    image_part: str = "image_url"
    # The tokens around an image's widened pads where its template writes
    # the placeholder alone (Muse Glimmer's <|image_start|> and
    # <|image_end|>, as its processor writes them); none where the template
    # writes them (Qwen's <|vision_start|> and <|vision_end|>).
    image_open: str | None = None
    image_close: str | None = None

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

    def declared_tools(self, tools):
        """A request's tools as its template declares them: each function
        with the fields function_defaults names that it leaves out."""
        if not tools or not self.function_defaults:
            return tools
        return [
            tool
            | {
                "function": copy.deepcopy(dict(self.function_defaults))
                | tool["function"]
            }
            for tool in tools
        ]

    def strength_options(self, effort, enable_thinking=None):
        """The template variables that set a request's reasoning strength
        (reasoning_strengths): of its effort, or of none where it turns
        thinking off without one; none where its format has no strengths or
        it names neither."""
        if effort is None and enable_thinking is False:
            effort = "none"
        strength = dict(self.reasoning_strengths).get(effort)
        return {} if strength is None else {self.reasoning_kwarg: strength}

    def strength_reasoning(self, effort=None, default_effort=None):
        """What /v1/models reports of reasoning for a format with reasoning
        strengths: the strengths a request may name and the one it gets
        unasked, the template's own (default_strength) or that of the
        server's default effort; only the server's effort's strength where it
        sets every request's (effort). The model decides whether to reason:
        thinks is None."""
        strengths = dict(self.reasoning_strengths)
        if effort is not None:
            return {"thinks": None, "efforts": [], "default": strengths[effort]}
        return {
            "thinks": None,
            "efforts": list(dict.fromkeys(strengths.values())),
            "default": self.default_strength
            if default_effort is None
            else strengths[default_effort],
        }

    @property
    def tags(self):
        """The tags the server reads its model's output by, each of which a
        family's tokenizer may hold as one token: the reasoning's opening and
        close, a call's tag and close, a call's other tags where they are
        tokens (call_syntax.tags_are_tokens) and the visible tags. Where the
        tokenizer holds one as a token, the server takes it only where the
        model wrote that token, and text that spells it is text
        (backend.CallbackStreamer), as a request's text that spells one is
        (tokenization.added_tokens)."""
        syntax = self.call_syntax
        tags = [
            self.think_open,
            self.think_close,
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
        the reasoning or leaves it out (Qwen's). A model that opens its
        reasoning itself (think_start_ids) reasons as it decides, at most
        told the effort (Inkling 2's, which still reasons at none), and no
        generation starts in its reasoning: a thinking budget caps the
        reasoning the model opens with those tokens."""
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
# <|end_message|>, every tag a special token, and may name a message between
# its opening and its kind, as the template names a tool's, which the
# response_template reads past whatever the kind; reasoning
# (<|content_thinking|>) may come again after text, the answer's text is
# <|content_text|>, and a tool error or a text-invoked tool's text is the
# answer's too, and a call is INKLING2_JSON. A turn ends with
# <|content_model_end_sampling|>, its EOS. The template tells the model the
# request's effort in a system message (none renders 0).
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
# Muse Glimmer's: a turn of messages, each <|start|>assistant, its
# recipient (" to=..."), <|message|> and its text, ended by <|eom|> where
# another follows; the generation prompt is <|start|>assistant alone. The
# model addresses its reasoning to itself (to=self), its answer to the user
# (to=user) and each call to its function (ATEM). <|end_of_text|> and the
# turn's end <|eot|> stop. The template tells the model the request's effort
# as a reasoning strength in its system message.
GLIMMER = ChatFormat(
    stop_tokens=("<|end_of_text|>", "<|eot|>"),
    think_open=" to=self<|message|>",
    think_close="<|eom|>",
    think_end_id=200007,
    think_start_ids=(328, 19669, 200023),
    call_open_id=None,
    call_syntax=ATEM,
    reasoning_switch=True,
    calls_end_reasoning=False,
    visible_tags=("<|start|>", "<|message|>", "<|eom|>"),
    message_boundary="<|eot|>",
    # A tool result is <|start|>tool NAME.
    turn_openings=("<|start|>user", "<|start|>assistant", "<|start|>tool"),
    image_pad="<|patch|>",
    answer_opens=("<|start|>assistant to=user<|message|>",),
    output_prefix="<|start|>assistant",
    function_defaults=(
        ("description", ""),
        ("parameters", {"type": "object", "properties": {}}),
    ),
    reasoning_strengths=(
        ("none", "low"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "xhigh"),
    ),
    default_strength="high",
    image_part="image",
    image_open="<|image_start|>",
    image_close="<|image_end|>",
)
# Muse Glimmer 1.5's (meta-models/Muse-Glimmer-1.5-30B): the same messages,
# ATEM calls and image pads, at the runtime's native window. Its template
# reads the effort as reasoning_effort, mapping low to xhigh itself (its
# default xhigh, where 1.0's is high), and its output may address a
# commentary between its calls: user-visible like its answer, and no turn's
# end, so its header joins the answer's among the framing the server drops.
# Text before its calls is a commentary's message too, as its template reads
# and re-renders it, so a grammar writes that message so.
GLIMMER15 = replace(
    GLIMMER,
    reasoning_kwarg="reasoning_effort",
    default_strength="xhigh",
    answer_opens=(
        "<|start|>assistant to=user<|message|>",
        "<|start|>assistant to=commentary<|message|>",
    ),
    pre_call_open="<|start|>assistant to=commentary<|message|>",
)
