"""Nemotron-Labs Cascade-3 chat format (server/chat_format.py NEMOTRON) against
the release's real chat_template.jinja: thinking switch (<think> / <think></think>),
</think> (id 13), Qwen3-Coder XML tool calls (<tool_call> id 14), and stop tokens
(</s> id 2, <|im_end|> id 11)."""

import json
import unittest
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from dev.tests.tool_output import project, tool_policy
from server import output as model_output
from server.chat_format import NEMOTRON
from server.chat_templates import ChatTemplates

TEMPLATE = (
    Path(__file__).resolve().parents[1]
    / "fixtures/chat_templates/nemotron_cascade3.jinja"
).read_text()

# Cascade-3's exact token IDs 0..15 from nvidia/Nemotron-Labs-Cascade-3-30B-A3B
# tokenizer_config.json.
CASCADE3_PREFIX_TOKENS = (
    ("<unk>", True),
    ("<s>", True),
    ("</s>", True),
    ("[INST]", True),
    ("[/INST]", True),
    ("[AVAILABLE_TOOLS]", True),
    ("[/AVAILABLE_TOOLS]", True),
    ("[TOOL_RESULTS]", True),
    ("[/TOOL_RESULTS]", True),
    ("[TOOL_CALLS]", True),
    ("<|im_start|>", True),
    ("<|im_end|>", True),
    ("<think>", False),
    ("</think>", False),
    ("<tool_call>", False),
    ("</tool_call>", False),
)

WEATHER_TOOL = {
    "get_weather": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
}


def _nemotron_tokenizer():
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    special = [
        AddedToken(tok, special=is_special)
        for tok, is_special in CASCADE3_PREFIX_TOKENS
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(
        [
            "You are helpful. What is the weather in Paris? "
            "<function=get_weather><parameter=city>Paris</parameter></function>"
            "It is sunny and 22C."
        ],
        trainer=trainer,
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="<|im_end|>",
        unk_token="<unk>",
        pad_token="<unk>",
        chat_template=TEMPLATE,
    )
    # Verify exact Cascade-3 IDs for every stop, think, and tool tag.
    assert tok.convert_tokens_to_ids("</s>") == 2
    assert tok.convert_tokens_to_ids("<|im_end|>") == 11
    assert tok.convert_tokens_to_ids("<think>") == 12
    assert tok.convert_tokens_to_ids("</think>") == 13
    assert tok.convert_tokens_to_ids("<tool_call>") == 14
    assert tok.convert_tokens_to_ids("</tool_call>") == 15
    return tok


def _split(text, *, thinking, tool_calls):
    splitter = model_output.ReasoningSplitter(
        thinking, tool_calls=tool_calls, chat_format=NEMOTRON
    )
    reasoning_parts, answer_parts = [], []
    # Stream in small chunks to exercise partial tag buffering too.
    events = []
    for i in range(0, len(text), 5):
        events.extend(splitter.put(text[i : i + 5]))
    events.extend(splitter.finish())
    for kind, chunk in events:
        if kind == "reasoning_content":
            reasoning_parts.append(chunk)
        else:
            answer_parts.append(chunk)
    return "".join(reasoning_parts), "".join(answer_parts)


class NemotronChatFormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = _nemotron_tokenizer()
        cls.templates = ChatTemplates(cls.tokenizer)

    def test_chat_format_contract_and_stop_tokens(self):
        self.assertEqual(NEMOTRON.stop_tokens, ("</s>", "<|im_end|>"))
        self.assertEqual(NEMOTRON.think_end_id, 13)
        self.assertEqual(NEMOTRON.think_start_ids, ())
        self.assertEqual(NEMOTRON.call_open_id, 14)
        self.assertTrue(NEMOTRON.reasoning_switch)
        self.assertTrue(NEMOTRON.calls_end_reasoning)
        self.assertIsNone(NEMOTRON.image_pad)
        self.assertEqual(
            [self.tokenizer.convert_tokens_to_ids(t) for t in NEMOTRON.stop_tokens],
            [2, 11],
        )

    def test_template_opens_and_closes_thinking_switch(self):
        messages = [{"role": "user", "content": "Hello"}]
        thinking_prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        self.assertTrue(thinking_prompt.endswith("<|im_start|>assistant\n<think>"))

        no_think_prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        self.assertTrue(
            no_think_prompt.endswith("<|im_start|>assistant\n<think></think>")
        )

    def test_reasoning_and_qwen_xml_tool_call_parsing(self):
        text = (
            "Need to check Paris weather.</think>\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>\n"
            "Paris\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        reasoning, answer = _split(text, thinking=True, tool_calls=True)
        self.assertEqual(reasoning, "Need to check Paris weather.")
        content, calls, _ = project(
            answer, tool_policy(WEATHER_TOOL), syntax=NEMOTRON.call_syntax
        )
        self.assertEqual(content.strip(), "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"}
        )

    def test_tool_call_ends_reasoning_without_explicit_think_close(self):
        text = (
            "Checking directly.\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>\n"
            "Paris\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        reasoning, answer = _split(text, thinking=True, tool_calls=True)
        self.assertEqual(reasoning, "Checking directly.\n")
        _, calls, _ = project(
            answer, tool_policy(WEATHER_TOOL), syntax=NEMOTRON.call_syntax
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"}
        )

    def test_plain_answer_with_thinking_disabled(self):
        reasoning, answer = _split(
            "It is sunny and 22C.", thinking=False, tool_calls=False
        )
        self.assertEqual(reasoning, "")
        self.assertEqual(answer, "It is sunny and 22C.")


if __name__ == "__main__":
    unittest.main()
