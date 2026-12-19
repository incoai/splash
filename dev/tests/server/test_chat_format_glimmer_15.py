"""Muse Glimmer 1.5's chat format over 1.0's: the same messages, ATEM calls
and pads, but its template reads the effort as reasoning_effort, which the
template maps to the strength itself (low to xhigh, its default xhigh), and
its output may address a commentary between its calls, user-visible like its
answer. Read, rendered and reported as the other formats' are."""

import json
import unittest
from dataclasses import replace
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from dev.tests import server_fixtures as fixtures
from dev.tests.tool_output import project, tool_policy
from server import constraints, tool_schema
from server import output as model_output
from server.chat_format import ATEM, GLIMMER, GLIMMER15
from server.chat_templates import ChatTemplates
from server.tokenization import PromptTokenizer

TEMPLATE = (
    Path(__file__).resolve().parents[1]
    / "fixtures/chat_templates/muse_glimmer_1_5.jinja"
).read_text()
# Muse Glimmer's special tokens, 1.5's vocabulary holding the same.
GLIMMER_SPECIAL = (
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|patch|>",
)
SCHEMAS = {
    "weather": {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "units": {"enum": ["metric", "imperial"]},
        },
        "required": ["city"],
    },
    "time": {"type": "object", "properties": {}},
}
# The output's own start, after the generation prompt <|start|>assistant.
REASONING = " to=self<|message|>"
ANSWER = "<|start|>assistant to=user<|message|>"
COMMENTARY = "<|start|>assistant to=commentary<|message|>"
# 1.5's template maps each strength to the number it writes.
STRENGTHS = {"low": "8", "medium": "32", "high": "256", "xhigh": "512"}


def glimmer15_tokenizer():
    """A byte-level BPE tokenizer with Muse Glimmer's special tokens, as its
    tokenizer.json adds them, and 1.5's chat template, the GGUF's embedded
    one."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ['assistant to=self Paris weather in metric units\n<atem:parameter name="'],
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    backend.add_special_tokens(
        [AddedToken(text, normalized=False) for text in GLIMMER_SPECIAL]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|begin_of_text|>",
        eos_token="<|end_of_text|>",
    )
    tokenizer.chat_template = TEMPLATE
    return tokenizer


def glimmer15_format(tokenizer):
    """Muse Glimmer 1.5's chat format over `tokenizer`'s token IDs."""
    opening = tuple(tokenizer.encode(GLIMMER15.think_open, add_special_tokens=False))
    return replace(
        GLIMMER15,
        think_end_id=tokenizer.convert_tokens_to_ids("<|eom|>"),
        think_start_ids=opening,
    )


def glimmer15_ready(tokenizer):
    """The Ready a 1.5 engine announces over `tokenizer`'s vocabulary."""
    from server import protocol as wire

    ids = tokenizer.convert_tokens_to_ids
    return wire.ReadyEvent(
        4, 4096, False, len(tokenizer), 9, tuple(map(ids, GLIMMER15.stop_tokens))
    )


def glimmer15_call(name, arguments):
    """A call as 1.5's template writes it, a message of its own: each value a
    string as its text, any other as JSON."""
    return (
        f'<|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
        + "".join(
            f'<atem:parameter name="{key}">{_text(value)}</atem:parameter>\n'
            for key, value in arguments.items()
        )
        + "</atem:invoke>\n</atem:function_calls>"
    )


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def first(message):
    """A message as the output's first writes it, after the generation
    prompt's <|start|>assistant."""
    return message.removeprefix(GLIMMER15.output_prefix)


def read(text, size, tools=True):
    """The reasoning, content and calls the server reads from `text` in
    pieces of `size` characters: ReasoningSplitter, then the projector."""
    splitter = model_output.ReasoningSplitter(False, tools, GLIMMER15)
    parts = [
        part
        for offset in range(0, len(text), size)
        for part in splitter.put(text[offset : offset + size])
    ]
    parts += splitter.finish()
    reasoning = "".join(value for kind, value in parts if kind == "reasoning_content")
    answer = "".join(value for kind, value in parts if kind == "content")
    content, calls, _ = project(
        answer,
        tool_policy(SCHEMAS) if tools else None,
        size=size,
        syntax=ATEM,
        think_close=GLIMMER15.think_close,
        framing=GLIMMER15.answer_opens,
    )
    return (
        reasoning,
        content,
        [
            (call["function"]["name"], json.loads(call["function"]["arguments"]))
            for call in calls
        ],
    )


class Glimmer15FormatTests(unittest.TestCase):
    """What 1.5 changes over 1.0's format: the effort's template variable,
    the default strength, and the commentary's header among the framing."""

    def test_the_effort_reaches_the_template_as_reasoning_effort(self):
        self.assertEqual(GLIMMER15.reasoning_kwarg, "reasoning_effort")
        for effort, strength in (
            ("none", "low"),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
        ):
            with self.subTest(effort=effort):
                self.assertEqual(
                    GLIMMER15.strength_options(effort), {"reasoning_effort": strength}
                )
        self.assertEqual(
            GLIMMER15.strength_options(None, enable_thinking=False),
            {"reasoning_effort": "low"},
        )

    def test_its_template_maps_the_strength_and_defaults_to_xhigh(self):
        self.assertEqual(GLIMMER.default_strength, "high")
        self.assertEqual(GLIMMER.reasoning_kwarg, "reasoning_strength")
        self.assertEqual(GLIMMER15.default_strength, "xhigh")

    def test_the_commentary_s_header_joins_the_answer_s_among_the_framing(self):
        self.assertEqual(
            GLIMMER15.answer_opens,
            (
                "<|start|>assistant to=user<|message|>",
                "<|start|>assistant to=commentary<|message|>",
            ),
        )

    def test_the_rest_is_muse_glimmer_1_0_s(self):
        for field in (
            "stop_tokens",
            "think_open",
            "think_close",
            "think_end_id",
            "think_start_ids",
            "call_open_id",
            "call_syntax",
            "reasoning_switch",
            "calls_end_reasoning",
            "visible_tags",
            "message_boundary",
            "turn_openings",
            "image_pad",
            "output_prefix",
            "function_defaults",
            "reasoning_strengths",
            "image_part",
            "image_open",
            "image_close",
        ):
            with self.subTest(field=field):
                self.assertEqual(getattr(GLIMMER15, field), getattr(GLIMMER, field))


class Glimmer15ReadingTests(unittest.TestCase):
    """The reasoning, a commentary, the answer and the calls of a turn's
    messages, read alike however the output is cut into pieces."""

    def assert_reads(self, text, expected, tools=True):
        for size in (len(text) or 1, *range(1, 12)):
            with self.subTest(size=size):
                self.assertEqual(read(text, size, tools), expected)

    def test_a_commentary_before_a_call_is_its_content(self):
        self.assert_reads(
            " to=commentary<|message|>Let me check.<|eom|>"
            + glimmer15_call("time", {}),
            ("", "Let me check.", [("time", {})]),
        )

    def test_reasoning_then_a_commentary_then_a_call(self):
        self.assert_reads(
            REASONING
            + "Check.<|eom|>"
            + COMMENTARY
            + "Looking.<|eom|>"
            + glimmer15_call("weather", {"city": "Paris", "days": 3}),
            ("Check.", "Looking.", [("weather", {"city": "Paris", "days": 3})]),
        )

    def test_the_commentary_s_header_is_dropped_wherever_it_starts(self):
        self.assert_reads(
            REASONING + "Hmm<|eom|>" + COMMENTARY + "It is 3 to=4 <b>.",
            ("Hmm", "It is 3 to=4 <b>.", []),
        )
        self.assert_reads(" to=commentary<|message|>Plain.", ("", "Plain.", []))

    def test_an_answer_after_a_commentary(self):
        # The commentary is the output's first message, in the continuation
        # form after the generation prompt; the answer repeats the prefix.
        self.assert_reads(
            " to=commentary<|message|>Working.<|eom|>" + ANSWER + "Done.",
            ("", "Working.Done.", []),
        )

    def test_output_cut_inside_a_header_has_no_text(self):
        for text, expected in (
            (REASONING + "Still", ("Still", "", [])),
            (" to=comm", ("", "", [])),
            (" to=user", ("", "", [])),
            (" to=self", ("", "", [])),
            ("", ("", "", [])),
        ):
            with self.subTest(text=text):
                self.assertEqual(read(text, 3), expected)

    def test_parallel_calls_without_reasoning(self):
        self.assert_reads(
            first(glimmer15_call("weather", {"city": "São Paulo", "units": "metric"}))
            + "<|eom|>"
            + glimmer15_call("time", {}),
            (
                "",
                "",
                [("weather", {"city": "São Paulo", "units": "metric"}), ("time", {})],
            ),
        )

    def test_without_tools_a_call_is_text(self):
        call = glimmer15_call("time", {})
        self.assert_reads(
            " to=user<|message|>Here:<|eom|>" + call,
            ("", "Here:" + call, []),
            tools=False,
        )


class Glimmer15PromptTests(unittest.TestCase):
    """1.5's template renders as shipped: its system block with the strength
    as a number, the effort's variable, a generation prompt that leaves
    reasoning to the model."""

    def frontend(self, **options):
        tokenizer = glimmer15_tokenizer()
        return fixtures.make_frontend(
            tokenizer,
            None,
            "test-model",
            4096,
            10,
            2,
            vision=False,
            chat_format=glimmer15_format(tokenizer),
            **options,
        )

    def test_one_generation_prompt(self):
        template = ChatTemplates(glimmer15_tokenizer()).select(None)
        self.assertEqual(
            {text for text, _ in template.generation_prompts.values()},
            {"<|start|>assistant"},
        )

    def test_models_report_its_strengths_as_efforts(self):
        efforts = ["low", "medium", "high", "xhigh"]
        for options, default in (
            ({}, "xhigh"),
            ({"default_reasoning_effort": "max"}, "xhigh"),
            ({"default_reasoning_effort": "none"}, "low"),
        ):
            with self.subTest(**options):
                self.assertEqual(
                    self.frontend(**options).reasoning,
                    {"thinks": None, "efforts": efforts, "default": default},
                )
        self.assertEqual(
            self.frontend(reasoning_effort="medium").reasoning,
            {"thinks": None, "efforts": [], "default": "medium"},
        )

    def test_an_effort_sets_the_reasoning_strength_and_leaves_the_rest_to_the_model(
        self,
    ):
        frontend = self.frontend()
        for options, strength in (
            # Unasked, the template's own strength governs: 1.5's is xhigh.
            ({}, "512"),
            ({"reasoning_effort": "none"}, "8"),
            ({"reasoning_effort": "minimal"}, "8"),
            ({"reasoning_effort": "low"}, "8"),
            ({"reasoning_effort": "medium"}, "32"),
            ({"reasoning_effort": "high"}, "256"),
            ({"reasoning_effort": "max"}, "512"),
            ({"chat_template_kwargs": {"enable_thinking": False}}, "8"),
            # A request's own template variable outranks its effort.
            (
                {
                    "reasoning_effort": "low",
                    "chat_template_kwargs": {"reasoning_effort": "xhigh"},
                },
                "512",
            ),
            ({"thinking_token_budget": 3}, "512"),
        ):
            with self.subTest(**options):
                body = fixtures.chat_body(**options)
                job = frontend.prepare(body, deadline=fixtures.FOREVER)
                self.assertFalse(job.thinking)
                self.assertEqual(
                    job.thinking_token_budget, options.get("thinking_token_budget")
                )
                prompt = frontend.apply_template(body, deadline=fixtures.FOREVER)
                self.assertIn(f"\n\nReasoning strength: {strength}.\n\n", prompt)
                self.assertEqual(prompt.count("Reasoning strength"), 1)
                self.assertTrue(
                    prompt.endswith(
                        "<|start|>user<|message|>hello<|eot|><|start|>assistant"
                    )
                )

    def test_the_system_block_states_its_identity_and_cutoff(self):
        prompt = self.frontend().apply_template(
            fixtures.chat_body(), deadline=fixtures.FOREVER
        )
        self.assertTrue(
            prompt.startswith(
                "<|begin_of_text|><|start|>system<|message|>"
                "You are an open source large language model trained by Meta "
                "Superintelligence Labs"
            )
        )
        self.assertIn("Knowledge cutoff: 2026-02-28.", prompt)

    def test_a_tool_conversation_renders_in_atem_markup(self):
        body = {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Look it up.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "arguments": '{"city": "Paris", "days": 2}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "weather", "parameters": SCHEMAS["weather"]},
                }
            ],
        }
        prompt = self.frontend().apply_template(body, deadline=fixtures.FOREVER)
        self.assertIn("Be brief.", prompt)
        self.assertIn('{"name": "weather"', prompt)
        self.assertTrue(
            prompt.endswith(
                "<|start|>user<|message|>Weather in Paris?<|eot|>"
                "<|start|>assistant to=self<|message|>Look it up.<|eom|>"
                + glimmer15_call("weather", {"city": "Paris", "days": 2})
                + '<|eot|><|start|>tool weather<|message|><tool_output name="weather">\n'
                "Sunny\n</tool_output><|eot|><|start|>assistant"
            ),
            prompt,
        )

    def test_content_with_calls_re_renders_as_a_commentary(self):
        # The template renders an assistant message with content and calls
        # as a commentary before them — the message a grammar writes before
        # 1.5's calls (the format's pre_call_open), so the next turn's
        # history repeats the tokens the output wrote.
        body = {
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "Looking.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "arguments": '{"city": "Paris", "days": 2}',
                            },
                        }
                    ],
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "weather", "parameters": SCHEMAS["weather"]},
                }
            ],
        }
        prompt = self.frontend().apply_template(body, deadline=fixtures.FOREVER)
        self.assertIn(
            "<|start|>assistant to=commentary<|message|>Looking.<|eom|>"
            + glimmer15_call("weather", {"city": "Paris", "days": 2}),
            prompt,
        )

    def test_a_tool_without_description_or_parameters_is_declared(self):
        # Its template writes both as JSON; a request may leave either out.
        body = fixtures.chat_body(
            tools=[{"type": "function", "function": {"name": "time"}}]
        )
        prompt = self.frontend().apply_template(body, deadline=fixtures.FOREVER)
        self.assertIn(
            '{"name": "time", "description": "", '
            '"parameters": {"type": "object", "properties": {}, '
            '"additionalProperties": false}}',
            prompt,
        )

    def test_prompt_tokens_are_reused_after_the_last_turn(self):
        tokenizer = glimmer15_tokenizer()
        cache = PromptTokenizer(
            tokenizer, GLIMMER15.message_boundary, fixtures.NATIVE_CONTEXT
        )
        self.assertTrue(cache.enabled)
        turn = "<|start|>user<|message|>" + "Paris weather " * 300 + "<|eot|>"
        first_prompt = turn + "<|start|>assistant"
        later = first_prompt + " to=user<|message|>Sunny.<|eot|>" + turn
        for text in (first_prompt, later):
            self.assertEqual(
                cache.encode(text),
                tokenizer(text, add_special_tokens=False)["input_ids"],
            )
        self.assertEqual(cache.stats()["hits"], 1)


class Glimmer15GrammarTests(unittest.TestCase):
    """Muse Glimmer 1.5's constrained output: its calls and answer as
    messages, compiled over a tokenizer that adds its tags as Muse Glimmer's
    does. Text before the calls is a commentary's message, as its template
    reads and re-renders an assistant message with calls; the whole answer
    stays the user's message."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = glimmer15_tokenizer()
        cls.chat_format = glimmer15_format(cls.tokenizer)
        cls.ready = glimmer15_ready(cls.tokenizer)
        cls.factory = constraints.ConstraintFactory(
            constraints.ConstraintFactory.table(
                cls.tokenizer, cls.chat_format, cls.ready.vocabulary_size
            ),
            cls.ready,
        )

    def policy(self, choice="auto", parallel=True, strict=False):
        tools = [
            {
                "type": "function",
                "function": {"name": name, "parameters": schema, "strict": strict},
            }
            for name, schema in SCHEMAS.items()
        ]
        return tool_schema.normalize_tools(tools, choice, parallel)[1]

    def accepts(self, grammar, text):
        matcher = self.factory.create(grammar).matcher
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return matcher.consume_tokens(tokens) and matcher.is_accepting()

    def test_text_before_the_calls_is_a_commentary_s_message(self):
        weather = glimmer15_call("weather", {"city": "Paris", "days": 3})
        time = glimmer15_call("time", {})
        think = REASONING + "Paris, then.<|eom|>"
        commentary = " to=commentary<|message|>Sure.<|eom|>"
        grammar = tool_schema.tool_grammar(
            self.policy("auto"), False, chat_format=self.chat_format
        )
        for text, accepted in (
            (first(weather), True),
            (commentary + weather, True),
            (think + COMMENTARY + "Sure.<|eom|>" + weather, True),
            (commentary + weather + "<|eom|>" + time, True),
            (" to=user<|message|>Sure.<|eom|>" + weather, False),
            (" to=commentary<|message|>Sure.", False),
            (" to=user<|message|>Sure.", True),
            ("Sure.", False),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.accepts(grammar, text), accepted)

    def test_a_required_choice_starts_with_a_call(self):
        weather = glimmer15_call("weather", {"city": "Paris", "days": 3})
        grammar = tool_schema.tool_grammar(
            self.policy("required"), False, chat_format=self.chat_format
        )
        for text, accepted in (
            (first(weather), True),
            (" to=commentary<|message|>Sure.<|eom|>" + first(weather), False),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.accepts(grammar, text), accepted)

    def test_the_answer_and_a_schema_s_json_stay_the_user_s_message(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
        beside = tool_schema.tool_grammar(
            self.policy(), False, schema, chat_format=self.chat_format
        )
        alone = tool_schema.tool_grammar(
            self.policy("none"), False, chat_format=self.chat_format
        )
        for grammar, text, accepted in (
            (beside, ' to=user<|message|>{"a": 1}', True),
            (beside, REASONING + "One.<|eom|>" + ANSWER + '{"a": 1}', True),
            (beside, ' to=commentary<|message|>{"a": 1}', False),
            (beside, '{"a": 1}', False),
            (beside, ' to=user<|message|>{"a": "1"}', False),
            (alone, " to=user<|message|>Hi.", True),
            (alone, REASONING + "x<|eom|>" + ANSWER + "Hi.", True),
            (alone, " to=commentary<|message|>Hi.", False),
            (alone, first(glimmer15_call("time", {})), False),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.accepts(grammar, text), accepted)


class Glimmer15TokenizerContractTests(unittest.TestCase):
    def test_glimmer_1_5_s_tokens_are_checked_against_its_format(self):
        from server import protocol as wire

        tokenizer = glimmer15_tokenizer()
        chat_format = glimmer15_format(tokenizer)
        constraints.validate_tokenizer(tokenizer, chat_format)
        ready = wire.ReadyEvent(
            4,
            4096,
            False,
            len(tokenizer),
            9,
            tuple(map(tokenizer.convert_tokens_to_ids, GLIMMER15.stop_tokens)),
        )
        constraints.check_capabilities(tokenizer, chat_format, ready)


if __name__ == "__main__":
    unittest.main()
