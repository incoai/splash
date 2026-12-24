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


# What an attribute value writes in place of the characters its tag reads,
# the & first: reading undoes them in reverse, an escape's own & last.
_ATTRIBUTE_ESCAPES = (
    ("&", "&amp;"),
    ('"', "&quot;"),
    ("'", "&#39;"),
    ("<", "&lt;"),
    (">", "&gt;"),
)


@dataclass(frozen=True, kw_only=True)
class ToolCallSyntax:
    """How a family's chat template lays a tool call out between call_tag
    and call_close: name_open, the function's name and name_close, then its
    arguments. Arguments of the "tags" kind are each argument, then
    arguments_close; an argument is key_open, its name and key_close, then
    value_open, its value and value_close. Before them a "tags" call may
    name its function again, between invoke_open and invoke_close, and the
    names inside its tags may be attribute values (attribute_names). Its
    arguments may stand in a block of their own inside the message that
    names the function, from block_open after name_close to block_close
    after arguments_close: the message is then a call only where the block
    opens.
    Arguments of the "json" kind are one JSON object of the function's name
    and its arguments under the keys the syntax states, {json_name_key:
    NAME, json_arguments_key: ARGUMENTS}, as the call's whole text before
    call_close, after the header that names the function (name_close ends
    it). Grammars write calls that way (tool_schema.py), and the projector
    reads them that way (output.py); a syntax that lays a call out otherwise
    is refused where it is defined.

    Arguments of the "gemma" kind are Gemma 4's own notation, which its
    template writes after the header (name_open, the name, name_close, "{"):
    `key:value` pairs joined by commas, then the object's "}", a string
    value between two string_quote tokens, a number, true, false or null as
    JSON spells it, an object as `{key:value,...}` with bare keys, a list as
    `[value,...]`. The projector reads them whole at the call's close
    (output.gemma_arguments) and the grammars write them in that notation
    (tool_schema)."""

    name_open: str
    name_close: str
    key_open: str
    key_close: str
    value_open: str
    value_close: str
    arguments_close: str
    # Whether each of its tags is a token of the family's tokenizer, as
    # call_tag and call_close are in every family's, which grammars then
    # write as that token; otherwise they write the tags as text.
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
    # A "gemma" call's string delimiter, one token of the family's
    # tokenizer; other kinds have none.
    string_quote: str | None = None
    # The tags around the function's name where a "tags" call names it again
    # after name_close, as a "json" call's object does; empty where it names
    # it once. Reading takes the name before name_close, and drops this one
    # with the other text before the first argument.
    invoke_open: str = ""
    invoke_close: str = ""
    # Whether the names inside its tags, the function's between invoke_open
    # and invoke_close and each argument's, are attribute values, written
    # with & " ' < and > escaped (escaped_name, read_name).
    attribute_names: bool = False
    # The tags that open and close the block a "tags" call's arguments stand
    # in, where the call is a message that any text may fill: the first after
    # name_close, the second after arguments_close; empty where the call's
    # own tags hold them. Reading takes a message to a name the request
    # declares no tool under for a call only where its block opens
    # (header_close) and ends a call at arguments_close with or without the
    # block's close.
    block_open: str = ""
    block_close: str = ""
    # Whether reading takes the block's opening and a value's close without
    # the space the layout sets after them (header_close, value_closes), as
    # its model may leave it out.
    layout_space_optional: bool = False

    def __post_init__(self):
        """A call's name ends at a tag after it (name_end). A "json" call
        names its function in a header before its object, which name_close
        ends, and states its object's keys; a "tags" call states none, and
        closes the name it writes again."""
        if self.arguments not in ("tags", "json", "gemma"):
            raise ValueError(
                f"a call's arguments are tags, json or gemma: {self.arguments!r}"
            )
        if not (self.name_close or self.key_open):
            raise ValueError("a call's name ends at a tag (name_close or key_open)")
        keys = (self.json_name_key, self.json_arguments_key)
        if self.arguments == "json" and not (self.name_close and all(keys)):
            raise ValueError(
                "a json call's header ends at name_close, and the call states "
                "its object's keys (json_name_key, json_arguments_key)"
            )
        if self.arguments != "json" and any(key is not None for key in keys):
            raise ValueError(f"a {self.arguments} call has no object keys")
        if (self.arguments == "gemma") != (self.string_quote is not None):
            raise ValueError("a gemma call, and only one, has a string delimiter")
        if self.arguments == "gemma" and not self.name_close:
            raise ValueError("a gemma call's header ends at name_close")
        if bool(self.invoke_open) != bool(self.invoke_close) or (
            self.invoke_open and self.arguments != "tags"
        ):
            raise ValueError(
                "a tags call that names its function again opens and closes "
                "that name (invoke_open, invoke_close)"
            )
        if bool(self.block_open) != bool(self.block_close) or (
            self.block_open and not (self.arguments == "tags" and self.name_close)
        ):
            raise ValueError(
                "a tags call whose arguments stand in a block opens it after "
                "its name_close and closes it (block_open, block_close)"
            )

    @property
    def call_open(self):
        """The text a call opens with, up to its function's name."""
        return self.call_tag + self.name_open

    def function_opening(self, name):
        """What follows call_tag in a call of tool `name`, up to its
        arguments: its name, the opening of the arguments' block where they
        stand in one (block_open), and that name again where the call writes
        it twice (invoke_open), as its tags hold a name."""
        opening = f"{self.name_open}{name}{self.name_close}{self.block_open}"
        if self.invoke_open:
            opening += self.invoke_open + self.escaped_name(name) + self.invoke_close
        return opening

    @property
    def header_close(self):
        """What follows a function's name where a message is a call only by
        its block (block_open): name_close and the block's opening, without
        the space the layout sets after it where reading takes it so
        (layout_space_optional); empty where the name alone makes the
        call."""
        if not self.block_open:
            return ""
        close = self.name_close + self.block_open
        return close.rstrip() if self.layout_space_optional else close

    def escaped_name(self, name):
        """A function's or an argument's name as the call's tags hold it:
        escaped where they hold it as an attribute value (attribute_names)."""
        if self.attribute_names:
            for character, escape in _ATTRIBUTE_ESCAPES:
                name = name.replace(character, escape)
        return name

    def read_name(self, text):
        """The name the call's tags hold as `text` (escaped_name)."""
        if self.attribute_names:
            for character, escape in reversed(_ATTRIBUTE_ESCAPES):
                text = text.replace(escape, character)
        return text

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
    def value_closes(self):
        """A value's close as reading takes it: value_close, and where its
        model may leave out the space the layout sets after it
        (layout_space_optional) also without that space."""
        closes = (self.value_close, self.value_close.rstrip())
        if self.layout_space_optional and closes[0] != closes[1]:
            return closes
        return closes[:1]

    @property
    def value_ends(self):
        """Where a value ends: at its close (value_closes) where a tag that
        may follow an argument follows it, so a value may hold the tags in
        any other order."""
        return tuple(
            close + tag for close in self.value_closes for tag in self.argument_tags
        )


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
# Gemma 4's, as its template lays a call out: <|tool_call>call:NAME{ then
# its arguments in Gemma's notation (key:value, strings between <|"|>
# tokens), then }<tool_call|>. The tags around the call and the string
# delimiter are special tokens; "call:" and the braces are text.
GEMMA4_CALL = ToolCallSyntax(
    name_open="call:",
    name_close="{",
    key_open="",
    key_close="",
    value_open="",
    value_close="",
    arguments_close="",
    tags_are_tokens=False,
    call_tag="<|tool_call>",
    call_close="<tool_call|>",
    arguments="gemma",
    string_quote='<|"|>',
)
# Muse Glimmer's, as its template lays a call out: the model's message to the
# function, <|start|>assistant to=NAME<|message|>, then a block of text tags
# that names the function again and holds each argument,
# <atem:function_calls>, <atem:invoke name="NAME">, an
# <atem:parameter name="KEY">VALUE</atem:parameter> for each and the two
# closes, a line each, the names attribute values and a value as it is, its
# space kept. A message holds one call, and <|eom|> closes it where another
# message follows. The call's name is the message's recipient, whose two
# tokens make the message a call's where the block opens it: a message to
# any other recipient with other text is text. The publisher's parser takes
# the invoke's name, an invoke in any text, a value up to its first
# </atem:parameter> and a call up to </atem:invoke>; reading here ends a
# call there too, with or without the line breaks and the block's close.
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
    # a template without a thinking switch leaves it to (Flint's), which a
    # thinking budget finds its block by; none where the generation prompt
    # opens it, as Qwen's do by the request's reasoning effort, and none
    # where think_open is not tokens alone but holds text between its tags
    # (frame_tags), a header, which a budget finds by think_header_ids.
    think_start_ids: tuple[int, ...]
    # The tokens of think_open where it is a header that names its message's
    # recipient between its tags (Muse Glimmer's), the recipient its token
    # before the last and every header's close its last, by which a thinking
    # budget finds each block the model opens (the request flag
    # THINKING_HEADER): the whole header, which no other message's opening
    # holds, and once the budget has run out, the model writes to another
    # recipient. None for every other format.
    think_header_ids: tuple[int, ...] = ()
    # Whether the model may open a reasoning block again after text, where
    # reasoning starts again; otherwise only the output's start reasons, and
    # think_open after text is text.
    reasoning_returns: bool = False
    # The texts that open a block of the answer's text, each closed by
    # text_close, which the answer's text leaves out; none for a format whose
    # answer is the text outside other blocks. The first opens an answer.
    # Each is a frame, as think_open is beside them (frame_tags).
    text_frames: tuple[str, ...] = ()
    text_close: str | None = None
    # The text frame, not the first, that holds the text of a turn that goes
    # on, before and between its calls, where a message in the answer's
    # frame ends the turn: a grammar writes such text there. None where the
    # answer's frame holds that text too.
    interim_frame: str | None = None
    # What sets the texts of two of the model's messages apart in the
    # answer's text, which is one text to a client: a blank line where each
    # text frame is a message of its own (Muse Glimmer's commentary and its
    # answer), as request preparation sets apart the system messages it
    # merges into one (chat_messages._merged). Empty where the texts join as
    # they are, as Inkling 2's blocks have.
    text_break: str = ""
    # What the generation prompt writes of the model's first message, the
    # start of each frame and of a call's opening, which the output goes on
    # from; empty where the prompt writes a whole opening or none of one.
    prompt_opens: str = ""
    # Whether the stop token that ends a turn closes its last message, which
    # then has no close of its own: a message closes itself only where
    # another follows it, and a grammar writes a turn as such messages
    # (tool_schema._turn). Otherwise every message closes, and the stop token
    # comes after the last close.
    stop_closes: bool = False
    # The token of call_syntax.call_tag.
    call_open_id: int
    # The layout of a call.
    call_syntax: ToolCallSyntax
    # Whether a request's reasoning effort or enable_thinking reaches the
    # model: the generation prompt opens the reasoning or leaves it out
    # (Qwen's), or the template tells the model the effort (Inkling 2's). A
    # model told nothing decides each turn, whatever the request says
    # (Flint's). Whether the effort turns the reasoning on and off is
    # prompt_switches_reasoning.
    reasoning_switch: bool
    # Whether a call may open inside the reasoning block, where a call may
    # follow: a call there interrupts the reasoning, which goes on after it,
    # and the block's own close ends it, not the call
    # (output.StreamingToolCallProjector). Otherwise a call's opening inside
    # the block is reasoning text, and the block closes before any call.
    calls_in_reasoning: bool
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
    # Literal sequences the template would rewrite even when they are not
    # tokenizer tokens. Quote them at the same boundary as added tokens.
    quote_literals: tuple[str, ...] = ()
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
    # The tokens the server sets before and after an image's widened
    # placeholder, one each, where the family's processor sets them around
    # what its template writes (Gemma 4's <|image> and <image|>); empty where
    # the template writes its own (Qwen's <|vision_start|>, Inkling 2's
    # <|content_image|>).
    image_open: str = ""
    image_close: str = ""
    # The template's placeholder for one video, one token, which the server
    # widens as the family's processor does: between video_open and
    # video_close, each of the video's temporal groups as the text of the
    # time it begins (video_timestamp, formatted with `timestamp` in seconds)
    # and its tokens, the placeholder's, the groups parted by
    # video_separator. None, and the rest empty, for a format that takes no
    # video, whose video parts are refused.
    video_pad: str | None = None
    video_open: str = ""
    video_separator: str = ""
    video_close: str = ""
    video_timestamp: str = ""
    # The close the chat template writes after a reply's reasoning, by which
    # the startup probe finds the thinking end a budget writes
    # (chat_templates._thinking_end): Qwen's </think> unless a format states
    # its own.
    template_think_close: str = THINK_END
    # What the chat template writes between a reply's reasoning and its
    # close, which the model writes itself at its reasoning's end and the
    # server returns in the reasoning: Gemma 4's line break. A history
    # message's reasoning renders without one at its end, as the model wrote
    # it. Empty where the template writes the reasoning as it is sent, or
    # strips it (Qwen's).
    template_think_separator: str = ""
    # Whether the generation prompt depends on how the conversation ends, so
    # that no one prompt serves every request: Gemma 4's template opens a new
    # model turn after a user's message but, after a tool result, lets the
    # model go on in the turn that called the tool, with the reasoning's
    # opening or nothing. Each request's is then what its own conversation
    # gains from add_generation_prompt, which may be empty
    # (frontend._conversation_generation_prompt).
    generation_prompt_varies: bool = False

    def __post_init__(self):
        """A format frames its answer's text with a close or not at all, and
        each frame and the close is its visible tags, with text at most
        between two of them (frame_tags), which a grammar writes as their
        tokens and that text: a format whose frames are anything else is
        refused where it is defined, not left out of every grammar. Its
        frames hold such text all or none: where they hold none, text after
        the tag that opens a message is a name the model gives it, which
        reading drops (ReasoningSplitter), and a frame that held text there
        would make it the frame's too. The generation prompt begins each of
        the model's messages or none (prompt_opens), and only framed ones.
        The text of a turn that goes on has a text frame of its own or the
        answer's (interim_frame), and only framed messages are closed by
        the turn's stop token (stop_closes). An image's placeholder stands
        between two tokens or none, and a video's with all its parts, in a
        format that takes images. A header that opens the reasoning is one of
        2 tokens or more, of a format whose reasoning returns after text,
        which no other tokens open. A reasoning that returns after text
        opens with its tokens (think_start_ids) or in a turn of messages
        (stop_closes), whose grammar holds it (tool_schema._turn)."""
        if bool(self.text_frames) != (self.text_close is not None):
            raise ValueError("a format that frames its answer's text closes it")
        if self.think_header_ids and (
            len(self.think_header_ids) < 2
            or self.think_start_ids
            or not self.reasoning_returns
        ):
            raise ValueError(
                "a header that opens the reasoning holds 2 tokens or more, of a "
                "format whose reasoning returns and has no other opening"
            )
        if self.interim_frame is not None and (
            self.interim_frame not in self.text_frames[1:]
        ):
            raise ValueError(
                "the frame of a turn's text before its calls is a text frame "
                "after the first (interim_frame)"
            )
        if self.reasoning_returns and not (self.think_start_ids or self.stop_closes):
            raise ValueError(
                "a format whose reasoning returns opens it with its tokens "
                "(think_start_ids) or writes its turn as messages (stop_closes)"
            )
        if self.stop_closes and not self.text_frames:
            raise ValueError(
                "the turn's stop token closes the last message of a format "
                "that frames its messages (stop_closes)"
            )
        if bool(self.image_open) != bool(self.image_close) or (
            self.image_open and not self.image_pad
        ):
            raise ValueError(
                "an image's placeholder stands between two tokens or none "
                "(image_open, image_close)"
            )
        video = (
            self.video_open,
            self.video_separator,
            self.video_close,
            self.video_timestamp,
        )
        if (self.video_pad is not None or any(video)) and not (
            self.video_pad and all(video) and self.image_pad
        ):
            raise ValueError(
                "a video's placeholder stands with its open, separator, close "
                "and time, in a format that takes images, or none of them do"
            )
        for text in self.frames + ((self.text_close,) if self.text_frames else ()):
            self.frame_tags(text)
        if self.frames_holding_text not in ((), self.frames):
            raise ValueError(
                "a format's frames hold text between their tags all or none"
            )
        opened = (*self.frames, self.call_syntax.call_open)
        if (self.prompt_opens and not self.frames) or not all(
            text.startswith(self.prompt_opens) for text in opened
        ):
            raise ValueError(
                "the generation prompt begins each frame and a call's opening "
                "(prompt_opens)"
            )

    @property
    def frames(self):
        """The openings of the model's own messages where the format frames
        its answer's text: each text frame, and the reasoning's beside
        them."""
        return self.text_frames + ((self.think_open,) if self.text_frames else ())

    @property
    def frames_holding_text(self):
        """The frames that hold text between their tags (frame_tags), in
        order: all of the format's frames or none, as it is refused where
        only some do (__post_init__). Empty where the frames are tags alone,
        or the format frames nothing."""
        return tuple(
            frame
            for frame in self.frames
            if any(part not in self.visible_tags for part in self.frame_tags(frame))
        )

    @property
    def header_tag(self):
        """The tag after which a message's header is text, up to the next
        tag: the tag that opens each of the model's messages, where the
        frames hold text between their tags (frames_holding_text), which is
        then a message's kind or the function its call names. No client
        receives that text, and no stop string is searched for in it
        (backend.CallbackStreamer). None where the frames are tags alone, or
        the format frames nothing."""
        return self.call_syntax.call_tag if self.frames_holding_text else None

    @property
    def reasoning_header(self):
        """The header of the reasoning's message, the text think_open holds
        after header_tag up to its next tag; None where messages hold no
        header text or think_open is no such frame."""
        if self.header_tag is None:
            return None
        parts = self.frame_tags(self.think_open)
        if len(parts) != 3 or parts[0] != self.header_tag:
            return None
        return parts[1]

    def call_is_frame(self, name):
        """Whether a call of tool `name` opens as one of the format's frames,
        which the server would read as that frame, its reasoning or its
        text, never as a call: a request cannot offer such a tool. Only a
        format whose frames hold text has such names: where they are tags
        alone, a call's opening goes on from its call_tag with its
        function's name, which holds no tag."""
        syntax = self.call_syntax
        opening = syntax.call_tag + syntax.function_opening(name)
        return any(opening.startswith(frame) for frame in self.frames)

    def tag_parts(self, text):
        """`text` of the template in the parts a grammar writes it in
        (tool_schema), in order: each visible tag in it, a token, and each
        run of text between them. A run holds no tag, so a part is a tag
        where it is one of the visible tags."""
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

    def frame_tags(self, text):
        """What a frame or a close is, in order (tag_parts): its visible
        tags, and the text between two of them where it holds any. It begins
        and ends with a tag, so that no text spells it. Raises ValueError
        for a text that is anything else."""
        parts = self.tag_parts(text)
        if not parts or not {parts[0], parts[-1]} <= set(self.visible_tags):
            raise ValueError(
                "a frame begins and ends with one of the format's visible "
                f"tags: {text!r}"
            )
        return parts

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
    def opens_own_reasoning(self):
        """Whether the model opens its reasoning itself: with the tokens of
        think_open (think_start_ids), or, where its reasoning returns after
        text (reasoning_returns), with think_open wherever it reasons,
        whatever that holds."""
        return bool(self.think_start_ids) or self.reasoning_returns

    @property
    def prompt_switches_reasoning(self):
        """Whether a request's effort turns the model's reasoning on and off:
        where it reaches the model through the generation prompt, which opens
        the reasoning or leaves it out (Qwen's). A model that opens its
        reasoning itself (opens_own_reasoning) reasons as it decides, at most
        told the effort (Inkling 2's, which still reasons at none), and no
        generation starts in its reasoning: a thinking budget caps the
        reasoning the model opens with budget_start_ids."""
        return self.reasoning_switch and not self.opens_own_reasoning

    @property
    def budget_start_ids(self):
        """The tokens a thinking budget finds the reasoning the model opens
        itself by (wire.ThinkingBudget's start): think_start_ids, or a
        header's think_header_ids; none where neither is."""
        return self.think_start_ids or self.think_header_ids

    @property
    def answer_opening(self):
        """What a generation prompt that begins the model's first message
        (prompt_opens) writes after it to start the model in its answer: the
        rest of the answer's frame, where a request turns its reasoning off
        and nothing else does, as the model then opens its reasoning itself
        (Muse Glimmer's). Empty where the prompt begins no message."""
        return (
            self.text_frames[0][len(self.prompt_opens) :] if self.prompt_opens else ""
        )

    @property
    def takes_thinking_budget(self):
        """Whether a thinking budget caps the model's reasoning: where the
        generation prompt opens it (prompt_switches_reasoning), or the model
        opens it with tokens the engine finds its block by
        (budget_start_ids). A model that opens its reasoning otherwise takes
        none: no request of it carries a budget or thinks strictly, whatever
        it or the server asks (frontend), and the options that set a budget
        or its end act on none of its models."""
        return self.prompt_switches_reasoning or bool(self.budget_start_ids)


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
    calls_in_reasoning=True,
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
    calls_in_reasoning=False,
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
    # Its template writes an image as <|content_image|><|unused_200054|>, the
    # placeholder one of the image's tokens, which preparation widens to all
    # of them (server/images.py prepare_inkling).
    image_pad="<|unused_200054|>",
)
# Gemma 4's (google/gemma-4-26B-A4B-it), as its template and
# generation_config lay a turn out: <|turn>ROLE\n ... <turn|>, the
# assistant's role "model". Stops are its generation_config's EOS ids, <eos>
# (1), the turn's close <turn|> (106) and <|tool_response> (50), which the
# model writes after its calls for the tool's result to follow. Reasoning is
# a channel the model opens itself, <|channel>thought\n ... <channel|>, as
# the template's <|think|> in the system turn tells it to (enable_thinking);
# without it the generation prompt writes an empty one, which closes it. The
# canonical template (the GGUF's) opens the channel itself after a tool
# result when thinking is on. A call is GEMMA4_CALL. Every tag is a special
# token, which decoding keeps as text (visible_tags). Its template writes an
# image as <|image|>, which the server widens to the image's soft tokens
# between <|image> and <image|>, as its processor does.
GEMMA4 = ChatFormat(
    stop_tokens=("<eos>", "<turn|>", "<|tool_response>"),
    think_open="<|channel>thought\n",
    think_close="<channel|>",
    think_end_id=101,
    think_start_ids=(100, 45518, 107),
    call_open_id=48,
    call_syntax=GEMMA4_CALL,
    reasoning_switch=True,
    calls_in_reasoning=False,
    visible_tags=(
        "<|channel>",
        "<channel|>",
        "<|tool_call>",
        "<tool_call|>",
        '<|"|>',
    ),
    message_boundary="<turn|>",
    # A tool result is the calling model turn's own.
    turn_openings=("<|turn>user", "<|turn>model"),
    image_pad="<|image|>",
    image_open="<|image>",
    image_close="<image|>",
    template_think_close="<channel|>",
    template_think_separator="\n",
    generation_prompt_varies=True,
)
# Muse Glimmer's (MuseGlimmer.hpp), as its template and its
# response_template lay a turn out: each of the model's messages is
# <|start|>assistant to=RECIPIENT<|message|> and its text, the two tags
# special tokens and the recipient text between them, and the generation
# prompt writes <|start|>assistant of the first. A message to self is
# reasoning, which may come again after text; one to user is the answer, and
# one to commentary the text beside its turn's calls, which the template
# renders an assistant's content as where it calls tools; any other
# recipient is a tool, and the message a call where it holds a call's block
# (MUSE_ATEM). <|eom|> closes a message that another follows, and <|eot|>,
# a stop token, the turn's last: a message to user ends the turn, so the
# text of a turn that goes on to a call is commentary's (interim_frame).
# The template tells the model the request's effort in its system message,
# low, medium, high or xhigh as a reasoning strength, and turns nothing off:
# the server serves a request that turns its reasoning off as
# Frontend._reasoning_off states, opening the answer (answer_opening) where
# the model should write no reasoning. A thinking budget caps the reasoning
# by its header (think_header_ids), whose recipient is one token, =self,
# where the other messages' headers write =user, = and their name's tokens.
MUSE_GLIMMER = ChatFormat(
    stop_tokens=("<|end_of_text|>", "<|eot|>"),
    think_open="<|start|>assistant to=self<|message|>",
    think_close="<|eom|>",
    think_end_id=200007,
    think_start_ids=(),
    # <|start|>, "assistant", " to", "=self", <|message|>: the ids its GGUF's
    # vocabulary (tokenizer.ggml.tokens) holds those pieces at, read with
    # gguf-py from Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf, and the ids the
    # tokenizer the installer derives from that GGUF and the tokenizer.json
    # Meta publishes both encode think_open as.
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
    # Its template writes an image as <|patch|> alone, and its processor
    # sets <|image_start|> and <|image_end|> around the image's tokens
    # (server/images.py prepare_muse); a video as <|video|> alone, which its
    # processor widens to its frames' groups, each after its time
    # (server/videos.py).
    image_pad="<|patch|>",
    image_open="<|image_start|>",
    image_close="<|image_end|>",
    video_pad="<|video|>",
    video_open="<|vid_start|>",
    video_separator="<|vid_frame_separator|>",
    video_close="<|vid_end|>",
    video_timestamp="Time: {timestamp:.1f}s",
)
