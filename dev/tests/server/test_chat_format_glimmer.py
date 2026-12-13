"""Muse Glimmer's chat format: a turn of messages, its reasoning addressed to
the model itself, its answer to the user and each call to its function in
ATEM markup, read, constrained and rendered as the other families' are."""

import base64
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from dev.tests import server_fixtures as fixtures
from dev.tests.tool_output import project, tool_policy
from server import backend as backend_api
from server import chat_templates, constraints, glimmer_images, images, tool_schema
from server import output as model_output
from server import protocol as wire
from server.chat_format import ATEM, GLIMMER, ToolCallSyntax
from server.chat_templates import ChatTemplates
from server.dialects import scoring
from server.tokenization import PromptTokenizer

TEMPLATE = (
    Path(__file__).resolve().parents[1]
    / "fixtures/chat_templates/muse_glimmer_gguf.jinja"
).read_text()
# Muse Glimmer's special tokens: its text, its messages' tags, its stops and
# its image's.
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


def glimmer_tokenizer():
    """A byte-level BPE tokenizer with Muse Glimmer's special tokens, as its
    tokenizer.json adds them, and its GGUF's chat template."""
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


def glimmer_format(tokenizer):
    """Muse Glimmer's chat format over `tokenizer`'s token IDs."""
    opening = tuple(tokenizer.encode(GLIMMER.think_open, add_special_tokens=False))
    return replace(
        GLIMMER,
        think_end_id=tokenizer.convert_tokens_to_ids("<|eom|>"),
        think_start_ids=opening,
    )


def glimmer_ready(tokenizer):
    ids = tokenizer.convert_tokens_to_ids
    return wire.ReadyEvent(
        4, 4096, False, len(tokenizer), 9, tuple(map(ids, GLIMMER.stop_tokens))
    )


def glimmer_call(name, arguments):
    """A call as Muse Glimmer's template writes it, a message of its own:
    each value a string as its text, any other as JSON."""
    return (
        f'<|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
        + "".join(
            f'<atem:parameter name="{key}">{_text(value)}</atem:parameter>\n'
            for key, value in arguments.items()
        )
        + "</atem:invoke>\n</atem:function_calls>"
    )


def first(message):
    """A message as the output's first writes it, after the generation
    prompt's <|start|>assistant."""
    return message.removeprefix(GLIMMER.output_prefix)


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def read(text, size, tools=True):
    """The reasoning, content and calls the server reads from `text` in
    pieces of `size` characters: ReasoningSplitter, then the projector."""
    splitter = model_output.ReasoningSplitter(False, tools, GLIMMER)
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
        think_close=GLIMMER.think_close,
        framing=GLIMMER.answer_opens,
    )
    return (
        reasoning,
        content,
        [
            (call["function"]["name"], json.loads(call["function"]["arguments"]))
            for call in calls
        ],
    )


class GlimmerReadingTests(unittest.TestCase):
    """The reasoning, the answer and the calls of a turn's messages, read
    alike however the output is cut into pieces."""

    def assert_reads(self, text, expected, tools=True):
        for size in (len(text) or 1, *range(1, 12)):
            with self.subTest(size=size):
                self.assertEqual(read(text, size, tools), expected)

    def test_reasoning_then_a_call(self):
        self.assert_reads(
            REASONING
            + "Check.<|eom|>"
            + glimmer_call("weather", {"city": "Paris", "days": 3}),
            ("Check.", "", [("weather", {"city": "Paris", "days": 3})]),
        )

    def test_parallel_calls_without_reasoning(self):
        self.assert_reads(
            first(glimmer_call("weather", {"city": "São Paulo", "units": "metric"}))
            + "<|eom|>"
            + glimmer_call("time", {}),
            (
                "",
                "",
                [("weather", {"city": "São Paulo", "units": "metric"}), ("time", {})],
            ),
        )

    def test_a_message_to_the_user_before_a_call_is_its_content(self):
        self.assert_reads(
            " to=user<|message|>Let me check.<|eom|>" + glimmer_call("time", {}),
            ("", "Let me check.", [("time", {})]),
        )

    def test_the_answer_s_header_is_dropped_wherever_it_starts(self):
        self.assert_reads(
            REASONING + "Hmm<|eom|>" + ANSWER + "It is 3 to=4 <b>.",
            ("Hmm", "It is 3 to=4 <b>.", []),
        )
        self.assert_reads(" to=user<|message|>Plain.", ("", "Plain.", []))

    def test_output_cut_inside_a_header_has_no_text(self):
        for text, expected in (
            (REASONING + "Still", ("Still", "", [])),
            (" to=us", ("", "", [])),
            (" to=self", ("", "", [])),
            ("", ("", "", [])),
        ):
            with self.subTest(text=text):
                self.assertEqual(read(text, 3), expected)

    def test_a_value_holds_any_tag_but_its_close_before_the_next_tag(self):
        value = 'a <atem:parameter name="x"> </atem:parameter> b </atem:invoke>\n'
        self.assert_reads(
            first(glimmer_call("weather", {"city": value})),
            ("", "", [("weather", {"city": value})]),
        )

    def test_without_tools_a_call_is_text(self):
        call = glimmer_call("time", {})
        self.assert_reads(
            " to=user<|message|>Here:<|eom|>" + call,
            ("", "Here:" + call, []),
            tools=False,
        )

    def test_reasoning_tokens_are_those_of_the_message_to_itself(self):
        texts = {1: "a", 2: " b", 5: " to", 6: "=self", 7: "<|message|>", 8: "<|eom|>"}
        tokenizer = SimpleNamespace(
            backend_tokenizer=None,
            decode=lambda ids: "".join(texts[token] for token in ids),
        )
        chat_format = replace(GLIMMER, think_start_ids=(5, 6, 7), think_end_id=8)
        for token_ids, expected in (
            ([5, 6, 7, 1, 2, 8, 1], 2),
            ([5, 6, 7, 1], 1),
            ([5, 1, 2], 0),
            ([1, 2], 0),
        ):
            with self.subTest(token_ids=token_ids):
                streamer = backend_api.CallbackStreamer(tokenizer, lambda *_: None)
                streamer.token_ids = token_ids
                self.assertEqual(
                    streamer.count_reasoning_tokens(chat_format, False, True), expected
                )


class GlimmerGrammarTests(unittest.TestCase):
    """Muse Glimmer's constrained output: its optional reasoning, then its
    calls and answer as messages, compiled over a tokenizer that adds its
    tags as Muse Glimmer's does."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = glimmer_tokenizer()
        cls.chat_format = glimmer_format(cls.tokenizer)
        cls.ready = glimmer_ready(cls.tokenizer)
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

    def test_calls_and_the_answer_are_messages_after_optional_reasoning(self):
        weather = glimmer_call("weather", {"city": "Paris", "days": 3})
        time = glimmer_call("time", {})
        think = REASONING + "Paris, then.<|eom|>"
        for choice in ("required", "auto"):
            for parallel in (True, False):
                grammar = tool_schema.tool_grammar(
                    self.policy(choice, parallel), False, chat_format=self.chat_format
                )
                auto = choice == "auto"
                for text, accepted in (
                    (first(weather), True),
                    (think + weather, True),
                    (first(weather) + "<|eom|>" + time, parallel),
                    (think + weather + "<|eom|>" + time, parallel),
                    (" to=user<|message|>Sure.", auto),
                    (" to=user<|message|>Sure.<|eom|>" + weather, auto),
                    (think + ANSWER + "Sure.<|eom|>" + weather, auto),
                    (first(weather) + "<|eom|>" + ANSWER + "Done.", False),
                    ("Sure.", False),
                    (first(glimmer_call("other", {})), False),
                ):
                    with self.subTest(choice=choice, parallel=parallel, text=text):
                        self.assertEqual(self.accepts(grammar, text), accepted)

    def test_strict_arguments_are_generated_in_the_markup(self):
        grammar = tool_schema.tool_grammar(
            self.policy("required", strict=True), False, chat_format=self.chat_format
        )
        for arguments, accepted in (
            ({"city": "Paris", "days": 3, "units": "metric"}, True),
            ({"city": "Paris"}, True),
            ({"city": "Paris", "days": "three"}, False),
            ({"city": "Paris", "units": "kelvin"}, False),
            ({"days": 3}, False),
            ({"city": "Paris", "other": 1}, False),
        ):
            with self.subTest(arguments=arguments):
                self.assertEqual(
                    self.accepts(grammar, first(glimmer_call("weather", arguments))),
                    accepted,
                )

    def test_free_arguments_take_any_name_without_the_key_s_quote(self):
        grammar = tool_schema.tool_grammar(
            self.policy("required"), False, chat_format=self.chat_format
        )
        for arguments, accepted in (
            ({"city": "Paris", "a b": "any\ntext", "n": 1}, True),
            ({'q"': 1}, False),
        ):
            with self.subTest(arguments=arguments):
                self.assertEqual(
                    self.accepts(grammar, first(glimmer_call("weather", arguments))),
                    accepted,
                )

    def test_what_the_grammar_writes_reads_back_as_written(self):
        arguments = {"city": "New York", "days": 2, "units": "imperial"}
        text = REASONING + "Check.<|eom|>" + glimmer_call("weather", arguments)
        grammar = tool_schema.tool_grammar(
            self.policy("required", strict=True), False, chat_format=self.chat_format
        )
        self.assertTrue(self.accepts(grammar, text))
        self.assertEqual(read(text, 5), ("Check.", "", [("weather", arguments)]))

    def test_a_response_schema_is_the_answer_s_message(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
        alone = tool_schema.json_grammar(schema, False, chat_format=self.chat_format)
        beside = tool_schema.tool_grammar(
            self.policy(), False, schema, chat_format=self.chat_format
        )
        for text, accepted in (
            (' to=user<|message|>{"a": 1}', True),
            (REASONING + "One.<|eom|>" + ANSWER + '{"a": 1}', True),
            ('{"a": 1}', False),
            (' to=user<|message|>{"a": "1"}', False),
        ):
            for grammar in (alone, beside):
                with self.subTest(text=text, grammar=grammar[:20]):
                    self.assertEqual(self.accepts(grammar, text), accepted)
        self.assertTrue(
            self.accepts(beside, first(glimmer_call("weather", {"city": "Paris"})))
        )

    def test_without_calls_the_answer_is_a_message_to_the_user(self):
        grammar = tool_schema.tool_grammar(
            self.policy("none"), False, chat_format=self.chat_format
        )
        for text, accepted in (
            (" to=user<|message|>Hi.", True),
            (REASONING + "x<|eom|>" + ANSWER + "Hi.", True),
            (first(glimmer_call("time", {})), False),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.accepts(grammar, text), accepted)

    def test_the_constraint_ends_at_either_stop_token(self):
        grammar = tool_schema.tool_grammar(
            self.policy(), False, chat_format=self.chat_format
        )
        for token in self.ready.stop_token_ids:
            with self.subTest(token=token):
                constraint = self.factory.create(grammar)
                self.assertEqual(constraint.eos_tokens, self.ready.stop_token_ids)
                constraint.commit(
                    self.tokenizer.encode(
                        " to=user<|message|>Done.", add_special_tokens=False
                    )
                )
                constraint.commit([token])
                constraint.finish()

    def test_the_syntax_is_a_value(self):
        self.assertIsInstance(ATEM, ToolCallSyntax)
        self.assertEqual(
            ATEM.call_tag + ATEM.function_opening("f"),
            '<|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name="f">\n',
        )
        self.assertEqual(
            ATEM.argument_tags,
            ('<atem:parameter name="', "</atem:invoke>", "</atem:function_calls>"),
        )


class GlimmerTokenizerContractTests(unittest.TestCase):
    def test_glimmer_s_tokens_are_checked_against_its_format(self):
        tokenizer = glimmer_tokenizer()
        chat_format = glimmer_format(tokenizer)
        constraints.validate_tokenizer(tokenizer, chat_format)
        constraints.check_capabilities(tokenizer, chat_format, glimmer_ready(tokenizer))
        for changed, text in (
            (
                replace(chat_format, think_start_ids=chat_format.think_start_ids[:-1]),
                GLIMMER.think_open,
            ),
            (
                replace(chat_format, think_end_id=chat_format.think_end_id + 1),
                "<|eom|>",
            ),
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(
                    constraints.TokenizerContractError,
                    f"tokenizer must encode {text!r}".replace("|", "\\|"),
                ):
                    constraints.validate_tokenizer(tokenizer, changed)

    def test_the_real_ids_are_glimmer_s(self):
        self.assertEqual(
            (
                GLIMMER.stop_tokens,
                GLIMMER.think_start_ids,
                GLIMMER.think_end_id,
                GLIMMER.call_open_id,
            ),
            (("<|end_of_text|>", "<|eot|>"), (328, 19669, 200023), 200007, None),
        )
        self.assertEqual(GLIMMER.call_syntax, ATEM)
        self.assertFalse(GLIMMER.calls_end_reasoning)
        # Its effort reaches the model as a strength, which turns no
        # reasoning on or off.
        self.assertTrue(GLIMMER.reasoning_switch)
        self.assertFalse(GLIMMER.prompt_switches_reasoning)


class GlimmerPromptTests(unittest.TestCase):
    """Muse Glimmer's template renders as shipped: its system block, the
    tools and calls of a history in ATEM markup, the tool's output, and a
    generation prompt that leaves reasoning to the model."""

    def frontend(self, **options):
        tokenizer = glimmer_tokenizer()
        return fixtures.make_frontend(
            tokenizer,
            None,
            "test-model",
            4096,
            10,
            2,
            vision=False,
            chat_format=glimmer_format(tokenizer),
            **options,
        )

    def test_one_generation_prompt(self):
        template = ChatTemplates(glimmer_tokenizer()).select(None)
        self.assertEqual(
            {text for text, _ in template.generation_prompts.values()},
            {"<|start|>assistant"},
        )

    def test_models_report_its_strengths_as_efforts(self):
        # The model decides whether to reason, so a request's effort turns
        # nothing off: it names how hard, as the template's strengths.
        efforts = ["low", "medium", "high", "xhigh"]
        for options, default in (
            ({}, "high"),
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

    def test_an_installation_records_the_report_a_server_starts_with(self):
        # The app offers Thinking's choices by the installer's record, read
        # from the tokenizer before any server runs.
        with tempfile.TemporaryDirectory() as directory:
            glimmer_tokenizer().save_pretrained(directory)
            recorded = chat_templates.tokenizer_reasoning(directory, GLIMMER)
        self.assertEqual(recorded, self.frontend().reasoning)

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
        self.assertTrue(
            prompt.startswith("<|begin_of_text|><|start|>system<|message|>Be brief.")
        )
        self.assertIn('{"name": "weather", "description": ', prompt)
        self.assertTrue(
            prompt.endswith(
                "<|start|>user<|message|>Weather in Paris?<|eot|>"
                "<|start|>assistant to=self<|message|>Look it up.<|eom|>"
                + glimmer_call("weather", {"city": "Paris", "days": 2})
                + '<|eot|><|start|>tool weather<|message|><tool_output name="weather">\n'
                "Sunny\n</tool_output><|eot|><|start|>assistant"
            ),
            prompt,
        )

    def test_a_strict_call_s_opening_is_checked_where_the_first_message_opens(self):
        # The prompt ends with <|start|>assistant: the output's first call
        # opens with its recipient, as the grammar writes it.
        tokenizer = glimmer_tokenizer()
        frontend = self.frontend(
            constraint_factory=constraints.ConstraintFactory(
                constraints.ConstraintFactory.table(
                    tokenizer, GLIMMER, glimmer_ready(tokenizer).vocabulary_size
                ),
                glimmer_ready(tokenizer),
            )
        )
        tool = {"name": "weather", "parameters": SCHEMAS["weather"], "strict": True}
        job = frontend.prepare(
            fixtures.chat_body(
                tools=[{"type": "function", "function": tool}], tool_choice="required"
            ),
            deadline=fixtures.FOREVER,
        )
        self.assertIsNotNone(job.constraint)

    def test_a_tool_without_description_or_parameters_is_declared(self):
        # Its template writes both as JSON without checking for them; a
        # request may leave either out.
        body = fixtures.chat_body(
            tools=[{"type": "function", "function": {"name": "time"}}]
        )
        prompt = self.frontend().apply_template(body, deadline=fixtures.FOREVER)
        self.assertIn(
            '{"name": "time", "description": "", '
            '"parameters": {"type": "object", "properties": {}}}',
            prompt,
        )

    def test_an_effort_sets_the_reasoning_strength_and_leaves_the_rest_to_the_model(
        self,
    ):
        frontend = self.frontend()
        for options, strength in (
            ({}, "high"),
            ({"reasoning_effort": "none"}, "low"),
            ({"reasoning_effort": "minimal"}, "low"),
            ({"reasoning_effort": "medium"}, "medium"),
            ({"reasoning_effort": "max"}, "xhigh"),
            ({"chat_template_kwargs": {"enable_thinking": False}}, "low"),
            # A request's own template variable outranks its effort.
            (
                {
                    "reasoning_effort": "low",
                    "chat_template_kwargs": {"reasoning_strength": "xhigh"},
                },
                "xhigh",
            ),
            ({"thinking_token_budget": 3}, "high"),
        ):
            with self.subTest(**options):
                body = fixtures.chat_body(**options)
                job = frontend.prepare(body, deadline=fixtures.FOREVER)
                self.assertFalse(job.thinking)
                # The model opens its reasoning itself (think_start_ids),
                # which a budget caps from its opening.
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

    def test_the_server_s_effort_sets_every_request_s_strength(self):
        frontend = self.frontend(reasoning_effort="minimal")
        body = fixtures.chat_body(
            reasoning_effort="xhigh",
            chat_template_kwargs={"reasoning_effort": "high"},
        )
        self.assertIn(
            "Reasoning strength: low.",
            frontend.apply_template(body, deadline=fixtures.FOREVER),
        )

    def test_scores_are_read_where_the_model_answers_without_reasoning(self):
        # Judgment and System One slots are read after an empty message to
        # itself, in the message to the user.
        frontend = self.frontend()
        judgment, _ = scoring.prepare_judgment(
            frontend,
            fixtures.judgment_body(),
            deadline=fixtures.FOREVER,
            disconnected=fixtures.stays_connected,
        )
        for job in (judgment,):
            self.assertTrue(
                frontend.tokenizer.decode(job.prompt_tokens).endswith(
                    "<|start|>assistant" + GLIMMER.think_open + "<|eom|>" + ANSWER
                )
            )

    def test_prompt_tokens_are_reused_after_the_last_turn(self):
        tokenizer = glimmer_tokenizer()
        cache = PromptTokenizer(
            tokenizer, GLIMMER.message_boundary, fixtures.NATIVE_CONTEXT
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


class GlimmerServingTests(fixtures.HarnessTestCase):
    """Muse Glimmer's output through the server: its reasoning, its message
    to the user and its calls, streamed or not, read from the tokens the
    engine returns."""

    FRAGMENTS = {
        40: REASONING,
        41: "Check the weather.",
        42: "<|eom|>",
        43: ANSWER + "Let me look.",
        44: "<|start|>assistant to=wea",
        45: 'ther<|message|><atem:function_calls>\n<atem:invoke name="weather">\n<atem:param',
        46: 'eter name="city">Par',
        47: 'is</atem:parameter>\n<atem:parameter name="days">3</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>",
        48: " to=user<|message|>Sunny.",
    }
    # Muse Glimmer's format over the fake vocabulary's IDs.
    CHAT_FORMAT = replace(GLIMMER, think_start_ids=(40,), think_end_id=42)

    def harness(self, *plans, **options):
        tokenizer = fixtures.TemplateTokenizer(TEMPLATE)
        tokenizer.fragments = self.FRAGMENTS
        tokenizer.backend_tokenizer = fixtures.byte_backend(self.FRAGMENTS)
        return super().harness(
            fixtures.FakeRuntime(*plans),
            tokenizer=tokenizer,
            chat_format=self.CHAT_FORMAT,
            **options,
        )

    def body(self, **extra):
        return fixtures.chat_body(
            tools=[
                {
                    "type": "function",
                    "function": {"name": "weather", "parameters": SCHEMAS["weather"]},
                }
            ],
            **extra,
        )

    def test_reasoning_text_and_a_call_read_from_the_output(self):
        output = [[40], [41], [42], [43], [42], [44], [45], [46], [47]]
        harness = self.harness(fixtures.Plan(output), fixtures.Plan(output))
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        self.assertEqual(status, 200, payload)
        response = json.loads(payload)
        message = response["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "Check the weather.")
        self.assertEqual(message["content"], "Let me look.")
        self.assertEqual(
            [
                (call["function"]["name"], call["function"]["arguments"])
                for call in message["tool_calls"]
            ],
            [("weather", '{"city":"Paris","days":3}')],
        )
        self.assertEqual(response["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(
            response["usage"]["completion_tokens_details"]["reasoning_tokens"], 1
        )
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(stream=True)
        )
        self.assertEqual(status, 200, payload)
        deltas = [
            event["choices"][0]["delta"]
            for event in fixtures.stream_events(payload)
            if event.get("choices")
        ]
        self.assertEqual(
            "".join(delta.get("reasoning_content") or "" for delta in deltas),
            "Check the weather.",
        )
        self.assertEqual(
            "".join(delta.get("content") or "" for delta in deltas), "Let me look."
        )
        self.assertEqual(
            "".join(
                call["function"].get("arguments", "")
                for delta in deltas
                for call in delta.get("tool_calls") or ()
            ),
            '{"city":"Paris","days":3}',
        )

    def test_an_answer_without_reasoning_is_its_text(self):
        harness = self.harness(fixtures.Plan([[48]]))
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        self.assertEqual(status, 200, payload)
        message = json.loads(payload)["choices"][0]["message"]
        self.assertEqual(message["content"], "Sunny.")
        self.assertNotIn("reasoning_content", message)

    def test_a_required_call_is_constrained_in_its_messages(self):
        factory = fixtures.FakeConstraintFactory()
        harness = self.harness(
            fixtures.Plan([[44], [45], [46], [47]]), constraint_factory=factory
        )
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(tool_choice="required")
        )
        self.assertEqual(status, 200, payload)
        message = json.loads(payload)["choices"][0]["message"]
        self.assertEqual(
            message["tool_calls"][0]["function"]["arguments"],
            '{"city":"Paris","days":3}',
        )
        (grammar,) = factory.grammars
        main = json.loads(grammar)["grammars"][0]["lark_grammar"]
        self.assertIn("start: think? (call_0) (next (call_0))*\n", main)
        self.assertIn(
            'think: " to=self" <|message|> TEXT <[42]> <|start|> "assistant"\n', main
        )
        self.assertIn('next: <[42]> <|start|> "assistant"\n', main)
        self.assertIn(
            'call_0: " to=" "weather" <|message|> '
            '"<atem:function_calls>\\n<atem:invoke name=\\"weather\\">\\n" '
            '@free_arguments "</atem:invoke>\\n" "</atem:function_calls>"\n',
            main,
        )


class GlimmerImageTests(unittest.TestCase):
    """An image in a Muse Glimmer request: its template writes <|patch|> for
    an image part, which the server widens to the image's merged tokens
    between <|image_start|> and <|image_end|>, as its processor does, of
    pixels resized as its processor resizes them, in 14-pixel patches."""

    def frontend(self, **options):
        tokenizer = glimmer_tokenizer()
        chat_format = glimmer_format(tokenizer)
        frontend = fixtures.make_frontend(
            tokenizer,
            None,
            "test-model",
            4096,
            10,
            2,
            vision=True,
            chat_format=chat_format,
            image_format=glimmer_images.GLIMMER_IMAGES,
            **options,
        )
        constraints.check_capabilities(
            tokenizer, chat_format, replace(glimmer_ready(tokenizer), vision=True)
        )
        return tokenizer, frontend

    def test_an_image_is_framed_and_widened(self):
        tokenizer, frontend = self.frontend()
        image = {"type": "image_url", "image_url": {"url": fixtures.png_data_url()}}
        text = {"type": "text", "text": "Paris"}
        body = fixtures.chat_body(messages=[{"role": "user", "content": [image, text]}])
        job = frontend.prepare(body, deadline=fixtures.FOREVER)
        ids = tokenizer.convert_tokens_to_ids
        # 64 x 64 pixels resize to 3 x 3 merge units of 28: 6 x 6 patches.
        (span,) = job.image_spans
        self.assertEqual((span.grid_height, span.grid_width, span.tokens), (6, 6, 9))
        pixels = job.pixel_provider(0)
        self.assertEqual(len(pixels), 84 * 84 * 3)
        self.assertEqual(span.pixel_bytes, len(pixels))
        tokens = list(job.prompt_tokens)
        self.assertEqual(tokens[span.offset - 1], ids("<|image_start|>"))
        self.assertEqual(tokens[span.offset : span.offset + 9], [ids("<|patch|>")] * 9)
        self.assertEqual(tokens[span.offset + 9], ids("<|image_end|>"))
        self.assertEqual(tokens.count(ids("<|patch|>")), 9)
        self.assertIn(
            "<|message|><|patch|>Paris<|eot|>",
            frontend.apply_template(body, deadline=fixtures.FOREVER),
        )
        # A count is the prompt generation prepares.
        self.assertEqual(
            frontend.count_tokens(body, deadline=fixtures.FOREVER), len(tokens)
        )

    def test_a_thin_image_stays_within_the_smallest_cap(self):
        # 100 x 10,000 pixels at the smallest cap, 64 merge units, are 0.8 x 80
        # units: the shorter side takes one and the longer the 64 left. The
        # processor's fallback, 1 x 80 units, would be 320 patches, past the
        # 256 the engine takes (max_patches).
        from PIL import Image

        _, frontend = self.frontend(max_image_pixels=images.MIN_PIXELS)
        limit = images.max_patches(images.MIN_PIXELS)
        for (height, width), grid in (
            ((100, 10_000), (2, 128)),
            ((10_000, 100), (128, 2)),
        ):
            with self.subTest(size=(height, width)):
                self.assertEqual(
                    glimmer_images.glimmer_resize(height, width, images.MIN_PIXELS),
                    (grid[0] * 14, grid[1] * 14),
                )
                buffer = io.BytesIO()
                Image.new("RGB", (width, height), (200, 30, 30)).save(
                    buffer, format="PNG"
                )
                url = (
                    "data:image/png;base64,"
                    + base64.b64encode(buffer.getvalue()).decode()
                )
                image = {"type": "image_url", "image_url": {"url": url}}
                body = fixtures.chat_body(
                    messages=[{"role": "user", "content": [image]}]
                )
                (span,) = frontend.prepare(body, deadline=fixtures.FOREVER).image_spans
                self.assertEqual(
                    (span.grid_height, span.grid_width, span.tokens), (*grid, 64)
                )
                self.assertEqual(span.grid_height * span.grid_width, limit)
                self.assertEqual(span.pixel_bytes, grid[0] * 14 * grid[1] * 14 * 3)

    def test_the_processor_resizes_as_mlx_vlm_s(self):
        # mlx-vlm's processing_muse_glimmer.smart_resize, run on these sizes
        # and budgets (4096 tokens, and those of 1 MP and of the smallest
        # budget, 64), gives these sides, but for 17 x 3000 at the smallest:
        # its 28 x 2968 are 106 units, past the 64, of which the server
        # takes all (test_a_thin_image_stays_within_the_smallest_cap).
        for (height, width), sides in (
            ((64, 64), ((84, 84), (84, 84), (84, 84))),
            ((1, 1), ((28, 28), (28, 28), (28, 28))),
            ((504, 560), ((504, 560), (504, 560), (196, 224))),
            ((3000, 4000), ((1540, 2044), (756, 1008), (196, 252))),
            ((1080, 1920), ((1092, 1932), (644, 1148), (168, 280))),
            ((2880, 1800), ((2240, 1400), (1092, 672), (280, 168))),
            ((17, 3000), ((28, 3024), (28, 3024), (28, 1792))),
        ):
            for budget, expected in zip(
                (images.MAX_PIXELS, 1_000_000, images.MIN_PIXELS), sides, strict=True
            ):
                with self.subTest(size=(height, width), budget=budget):
                    self.assertEqual(
                        glimmer_images.glimmer_resize(height, width, budget), expected
                    )


if __name__ == "__main__":
    unittest.main()
