"""Muse Glimmer's output read by its channel headers (output.ChannelSplitter):
<|start|>assistant to=RECIPIENT<|message|> blocks, the first without its
<|start|>assistant (the generation prompt's end), closed by <|eom|> or the
next block's <|start|>; to=self is reasoning, to=user the answer, any other
recipient a call whose text the answer keeps for the projector."""

import unittest

from server import output as model_output
from server.chat_format import GLIMMER

CALL = (
    '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">Paris</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)


def split(text, size=None):
    splitter = model_output.ChannelSplitter(False, False, GLIMMER)
    size = size or len(text) or 1
    parts = []
    for offset in range(0, len(text), size):
        parts += splitter.put(text[offset : offset + size])
    parts += splitter.finish()
    joined = {}
    for kind, value in parts:
        joined[kind] = joined.get(kind, "") + value
    return joined, splitter


class ChannelSplitterTest(unittest.TestCase):
    def check(self, text, expected, reasoning_at_end=False):
        for size in (None, 1, 2, 3, 5, 7, 11):
            with self.subTest(size=size):
                joined, splitter = split(text, size)
                self.assertEqual(joined, expected)
                self.assertEqual(splitter.reasoning, reasoning_at_end)

    def test_format_reads_channels(self):
        self.assertTrue(GLIMMER.recipient_channels)

    def test_reasoning_then_answer(self):
        self.check(
            " to=self<|message|>The user wants two sentences.<|eom|>"
            "<|start|>assistant to=user<|message|>Paris is the capital.",
            {
                "reasoning_content": "The user wants two sentences.",
                "content": "Paris is the capital.",
            },
        )

    def test_answer_alone(self):
        self.check(" to=user<|message|>Hello.", {"content": "Hello."})

    def test_block_closed_by_next_start(self):
        self.check(
            " to=self<|message|>think<|start|>assistant to=user<|message|>done",
            {"reasoning_content": "think", "content": "done"},
        )

    def test_reasoning_returns_after_a_call(self):
        self.check(
            " to=self<|message|>a<|eom|><|start|>assistant to=get_weather<|message|>"
            + CALL
            + "<|eom|><|start|>assistant to=self<|message|>b",
            {"reasoning_content": "ab", "content": CALL},
            reasoning_at_end=True,
        )

    def test_output_without_header_is_text(self):
        self.check("Summarise the notes.", {"content": "Summarise the notes."})

    def test_header_cut_by_the_limit_is_dropped(self):
        self.check(
            " to=self<|message|>x<|eom|><|start|>assistant to=us",
            {"reasoning_content": "x"},
        )

    def test_spelled_tag_is_text(self):
        # A tag the model spelled with other tokens carries the mark
        # (mark_spelled_tags) and is not a header.
        spelled = "<" + model_output.SPELLED_TAG_MARK + "|eom|>"
        self.check(
            " to=user<|message|>a" + spelled + "b",
            {"content": "a" + spelled + "b"},
        )

    def test_long_non_header_is_text(self):
        text = " to=" + "x" * 300
        self.check(text, {"content": text})

    def test_header_with_message_past_the_limit_is_text(self):
        # A recipient longer than MAX_HEADER is not a header however the
        # output is split (whole or one character at a time).
        text = " to=" + "x" * 300 + "<|message|>hello"
        self.check(text, {"content": text})

    def test_header_within_the_limit_is_a_header(self):
        limit = model_output.ChannelSplitter.MAX_HEADER
        prefix, message = " to=", "<|message|>"
        room = limit - len(prefix) - len(message)
        self.check(prefix + "a" * room + message + "hi", {"content": "hi"})
        text = prefix + "a" * (room + 1) + message + "hi"
        self.check(text, {"content": text})

    def test_recipient_with_space_before_message_is_text(self):
        # The stream ends inside a header-like text whose recipient can no
        # longer be one: it is the answer's text, not dropped.
        self.check(" to=user hello world", {"content": " to=user hello world"})
        text = " to=user hello<|message|>x"
        joined, _ = split(text, None)
        self.assertEqual(joined, {"content": text})

    def test_marker_inside_recipient_is_no_header(self):
        # A block marker ends a header's recipient, whole or streamed.
        self.check(
            " to=a<|eom|>b<|message|>hi",
            {"content": " to=ab<|message|>hi"},
        )
        self.check(
            " to=a<|start|>b<|message|>hi",
            {"content": " to=a<|start|>b<|message|>hi"},
        )


if __name__ == "__main__":
    unittest.main()
