import json
import tempfile
import unittest
from pathlib import Path

from dev.tests.install.test_gguf_hy4 import VOCABULARY, tokenizer
from dev.tests.server.test_quoted_tokens import served
from dev.tests.tool_output import Reader
from server import constraints, tool_schema
from server.chat_format import HY4, HY4_OPENSOURCE, with_tokenizer_chat_format
from server.chat_templates import ChatTemplates, render_chat_template, template_options
from server.dialects import scoring
from server.protocol import ReadyEvent

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    "required": ["city", "days"],
    "additionalProperties": False,
}
TOOLS = [
    {
        "type": "function",
        "function": {"name": "weather", "parameters": SCHEMA, "strict": True},
    },
]
MESSAGES = [{"role": "user", "content": "What's the weather?"}]
CALL = (
    "<tool_calls:6124c78e><tool_call:6124c78e>weather"
    "<arg_key:6124c78e>city</arg_key:6124c78e><arg_value:6124c78e>Paris</arg_value:6124c78e>"
    "<arg_key:6124c78e>days</arg_key:6124c78e><arg_value:6124c78e>3</arg_value:6124c78e>"
    "</tool_call:6124c78e></tool_calls:6124c78e>"
)


class Hy4FormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.tokenizer = tokenizer(Path(temporary.name))
        cls.ready = ReadyEvent(4, 4096, False, VOCABULARY, 9, (120025,))
        cls.factory = constraints.ConstraintFactory(
            constraints.ConstraintFactory.table(
                cls.tokenizer, HY4, cls.ready.vocabulary_size
            ),
            cls.ready,
        )

    def test_native_stop_and_think_tokens(self):
        constraints.validate_tokenizer(self.tokenizer, HY4)
        constraints.check_capabilities(self.tokenizer, HY4, self.ready)
        self.assertEqual(HY4.stop_tokens, ("<｜hy_end:6124c78e｜>",))
        self.assertEqual(
            self.tokenizer.encode(HY4.think_open, add_special_tokens=False), [120029]
        )
        other = ReadyEvent(4, 4096, False, VOCABULARY, 9, (120008, 120025))
        with self.assertRaisesRegex(
            constraints.TokenizerContractError, "native model stops"
        ):
            constraints.check_capabilities(self.tokenizer, HY4, other)
        reader = Reader(None, chat_format=HY4, thinking=True)
        reasoning, content, *_ = reader.read("Checking</think:6124c78e>Result")
        self.assertEqual((reasoning, content), ("Checking", "Result"))

    def test_opensource_control_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            public = tokenizer(Path(directory), suffix="opensource")
            self.assertIs(with_tokenizer_chat_format(HY4, self.tokenizer), HY4)
            fmt = with_tokenizer_chat_format(HY4, public)
            self.assertIs(fmt, HY4_OPENSOURCE)
            constraints.validate_tokenizer(public, fmt)
            constraints.check_capabilities(public, fmt, self.ready)
            public.chat_template = public.chat_template.replace(
                "['max', 'high', 'low', 'no_think']", "['max', 'high', 'no_think']"
            )
            templates = ChatTemplates(
                public, efforts=fmt.efforts, names=fmt.template_names
            )
            self.assertEqual(templates.select(None).reasoning["default"], "high")
            self.assertEqual(
                templates.select(None).reasoning["efforts"], ["high", "max"]
            )
            for effort in ("minimal", "low"):
                prompt, _ = render_chat_template(
                    public,
                    MESSAGES,
                    {
                        "tokenize": False,
                        **template_options(
                            reasoning_effort=effort,
                            preserve_thinking=None,
                            tools=None,
                            add_generation_prompt=True,
                        ),
                    },
                    efforts=fmt.efforts,
                    names=fmt.template_names,
                )
                self.assertIn("reasoning_effort:high", prompt)
            prompt, _ = render_chat_template(
                public,
                MESSAGES,
                template_options(
                    reasoning_effort="none",
                    preserve_thinking=None,
                    tools=None,
                    add_generation_prompt=True,
                )
                | {"tokenize": False},
                efforts=fmt.efforts,
                names=fmt.template_names,
            )
            self.assertTrue(prompt.endswith("<think:opensource></think:opensource>"))

    def test_embedded_template_reasoning_effort_aliases(self):
        templates = ChatTemplates(
            self.tokenizer, efforts=HY4.efforts, names=HY4.template_names
        )
        self.assertEqual(
            templates.select(None).reasoning["efforts"], ["low", "high", "max"]
        )
        self.assertEqual(templates.select(None).reasoning["default"], "high")
        for effort, native in (
            ("none", "no_think"),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "max"),
            ("max", "max"),
        ):
            with self.subTest(effort=effort):
                options = template_options(
                    reasoning_effort=effort,
                    preserve_thinking=None,
                    tools=None,
                    add_generation_prompt=True,
                )
                prompt, _ = render_chat_template(
                    self.tokenizer,
                    MESSAGES,
                    options | {"tokenize": False},
                    HY4.efforts,
                    HY4.template_names,
                )
                self.assertIn(f"reasoning_effort:{native}", prompt)
                close = HY4.think_close if effort == "none" else ""
                self.assertTrue(prompt.endswith(HY4.think_open + close))

    def test_a_score_is_read_past_an_empty_block_of_reasoning(self):
        app = next(family for family in served() if family.name == "hy4").app
        _, _, text = scoring.encode_prompt(
            app.prompt_tokenizer,
            app.chat_templates.select(None).source,
            MESSAGES,
            (),
            chat_format=HY4,
            admit=lambda count: None,
            checkpoint=lambda: None,
        )
        self.assertIn("reasoning_effort:no_think", text)
        self.assertTrue(text.endswith(HY4.think_open + HY4.think_close), text)

    def test_tool_calls_render_constrain_and_parse_with_suffixed_tags(self):
        messages = MESSAGES + [
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {
                            "name": "weather",
                            "arguments": {"city": "Paris", "days": 3},
                        },
                    }
                ],
            },
        ]
        rendered, _ = render_chat_template(
            self.tokenizer,
            messages,
            {"tokenize": False, "tools": TOOLS},
            HY4.efforts,
            HY4.template_names,
        )
        self.assertIn(CALL, rendered)
        for choice, text in (("required", CALL), ("auto", "Checking." + CALL)):
            with self.subTest(choice=choice):
                _, policy = tool_schema.normalize_tools(TOOLS, choice, True)
                grammar = tool_schema.tool_grammar(policy, False, chat_format=HY4)
                matcher = self.factory.create(grammar).matcher
                self.assertTrue(
                    matcher.consume_tokens(
                        self.tokenizer.encode(text, add_special_tokens=False)
                    ),
                    matcher.get_error(),
                )
                self.assertTrue(matcher.is_accepting())
                # The frontend's check that a strict tool's call can begin
                # (Frontend._call_openings) passes through the block's tag.
                opening = self.tokenizer.encode(
                    HY4.call_syntax.first_call_opening("weather"),
                    add_special_tokens=False,
                )
                self.factory.create(
                    grammar, prefixes=lambda: [(opening, "weather cannot begin")]
                )
                _, content, calls, _ = Reader(policy, chat_format=HY4).read(text)
                self.assertEqual(content, text.removesuffix(CALL))
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["function"]["name"], "weather")
                self.assertEqual(
                    json.loads(calls[0]["function"]["arguments"]),
                    {"city": "Paris", "days": 3},
                )
