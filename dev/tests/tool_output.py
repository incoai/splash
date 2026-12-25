"""Tool-call grammars and output as a request produces them, for tests."""

from server import output, tool_schema
from server.backend import CallbackStreamer
from server.chat_format import FLINT, INKLING2, MUSE_GLIMMER, QWEN, QWEN_XML, TEKKEN


def argument_grammar(schema, syntax=QWEN_XML):
    """The argument grammar of a strict tool whose parameters are `schema`,
    framed within a request's budget as ToolPolicy frames it, in `syntax`'s
    tags (Qwen's unless a test passes another)."""
    policy = tool_schema.ToolPolicy(
        schemas={"tool": schema},
        required=False,
        parallel=True,
        strict=frozenset({"tool"}),
        constrained=True,
    )
    return tool_schema._argument_grammar(policy.argument_schemas["tool"], syntax)


def tool_policy(schemas):
    """The policy of a request that offers each tool named in `schemas` with
    its parameter schema."""
    tools = [
        {"type": "function", "function": {"name": name, "parameters": schema}}
        for name, schema in schemas.items()
    ]
    return tool_schema.normalize_tools(tools, "auto", True)[1]


class Reader(output.OutputReader):
    """Reads an output whose calls are in `syntax`'s layout, or in `chat_format`, as a request
    that offers `policy`'s tools does. An answer of messages starts in the first one's text,
    unless `begun` is false."""

    def __init__(
        self,
        policy,
        request_id="test",
        structured=False,
        syntax=QWEN_XML,
        streaming=False,
        chat_format=None,
        thinking=False,
        begun=True,
    ):
        chat_format = chat_format or next(
            each
            for each in (QWEN, FLINT, INKLING2, MUSE_GLIMMER, TEKKEN)
            if each.call_syntax is syntax
        )
        super().__init__(
            chat_format, policy, request_id, thinking, begun, structured, streaming
        )
        self.events = []

    def put(self, text):
        events = super().put(text)
        self.events += events
        return events

    def finish(self, incomplete=False):
        """The content, the calls and the events owed."""
        owed = super().finish(incomplete)
        self.events += owed
        return streamed_text(self.events), self.calls, owed

    def read(self, pieces, incomplete=False):
        """The reasoning, the content, the calls and the other events of a whole output."""
        for piece in pieces:
            self.put(piece)
        content, calls, _ = self.finish(incomplete)
        reasoning = [text for kind, text in self.events if kind == "reasoning_content"]
        events = [event for event in self.events if event[0] != "reasoning_content"]
        return "".join(reasoning), content, calls, events


def reasoning_tokens(
    tokenizer, token_ids, chat_format, thinking=False, tool_calls=True, tags=()
):
    """How many tokens of the output are reasoning, and whether it ends inside it."""
    policy = tool_policy({"f": {"type": "object"}}) if tool_calls else None
    reader = Reader(policy, chat_format=chat_format, thinking=thinking, begun=False)
    streamer = CallbackStreamer(tokenizer, reader.put, tags=tags)
    streamer.put_tokens(token_ids)
    streamer.end()
    reader.finish()
    return reader.reasoning_tokens(streamer.text_starts), reader.reasoning


def put(reader, text, size=None):
    """The events of putting `text` into `reader`, whole or in chunks of
    `size` characters."""
    size = size or len(text) or 1
    events = []
    for offset in range(0, len(text), size):
        events += reader.put(text[offset : offset + size])
    return events


def read_output(
    text, policy, request_id="test", incomplete=False, size=None, syntax=QWEN_XML
):
    """Read `text` as a request does, whole or in chunks of `size` characters, with its
    calls in `syntax`'s layout (Qwen's unless a test passes another), to its end. Returns
    the content, the calls and the events, those the end still owed last."""
    reader = Reader(policy, request_id, syntax=syntax)
    events = put(reader, text, size)
    content, calls, owed = reader.finish(incomplete)
    return content, calls, events + owed


def streamed_text(events):
    return "".join(value for kind, value in events if kind == "content")


def streamed_arguments(events):
    return "".join(
        value["function"].get("arguments", "")
        for kind, value in events
        if kind == "tool"
    )
