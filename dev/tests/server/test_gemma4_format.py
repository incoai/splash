"""Gemma 4's chat format: its reasoning channel, its call notation
(<|tool_call>call:NAME{key:value}<tool_call|>, strings between <|"|>
tokens), its grammar, its tokenizer's added tokens kept from client text, and
a generation prompt each conversation finds for itself. The tests that read
the real tokenizer (tokenizer.json, 32 MB, not a fixture) run where
SPLASH_GEMMA4_TOKENIZER names its folder, and are skipped elsewhere."""

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

from dev.tests import server_fixtures as fixtures
from server import backend as backend_api
from server import constraints, serve_options, tool_schema
from server import output as model_output
from server.chat_format import (
    FLINT,
    GEMMA4,
    GEMMA4_CALL,
    INKLING2,
    QWEN,
    ToolCallSyntax,
)
from server.chat_messages import normalize_messages, template_messages
from server.chat_templates import ChatTemplateError, ChatTemplates, template_options
from server.latency import LatencyMetrics
from server.tokenization import PromptTokenizer

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/chat_templates"
TEMPLATE = (FIXTURES / "gemma4.jinja").read_text()
MLX_TEMPLATE = (FIXTURES / "gemma4_mlx.jinja").read_text()
TOKENIZER = Path(os.environ.get("SPLASH_GEMMA4_TOKENIZER") or "/nonexistent")
Q = '<|"|>'
SCHEMAS = {
    "weather": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
    "run": {"type": "object", "properties": {"code": {"type": "string"}}},
}


def tool_policy(choice="auto", parallel=True):
    tools = [
        {"type": "function", "function": {"name": name, "parameters": schema}}
        for name, schema in SCHEMAS.items()
    ]
    return tool_schema.normalize_tools(tools, choice, parallel)[1]


def project(text, size=None, incomplete=False, streaming=False):
    projector = model_output.StreamingToolCallProjector(
        tool_policy(),
        "test",
        syntax=GEMMA4_CALL,
        think_close=GEMMA4.think_close,
        streaming=streaming,
    )
    size = size or len(text) or 1
    events = []
    for offset in range(0, len(text), size):
        events += projector.put(text[offset : offset + size])
    content, calls, owed = projector.finish(incomplete)
    return content, calls, events + owed


def split(text, thinking=False, size=None, tool_calls=True):
    splitter = model_output.ReasoningSplitter(thinking, tool_calls, GEMMA4)
    size = size or len(text) or 1
    parts = []
    for offset in range(0, len(text), size):
        parts += splitter.put(text[offset : offset + size])
    parts += splitter.finish()
    joined = {}
    for kind, value in parts:
        joined[kind] = joined.get(kind, "") + value
    return joined


class GemmaArgumentTests(unittest.TestCase):
    def test_values_read_as_the_json_they_stand_for(self):
        text = (
            f'city:{Q}Paris, "FR"{Q},days:3,ratio:-1.5e3,ok:true,no:false,'
            f"none:null,py:None,list:[1,{Q}a{Q},[]],obj:{{inner:{Q}x{Q},n:{{}}}}}}"
        )
        self.assertEqual(
            model_output.gemma_arguments(text, Q),
            {
                "city": 'Paris, "FR"',
                "days": 3,
                "ratio": -1500.0,
                "ok": True,
                "no": False,
                "none": None,
                "py": None,
                "list": [1, "a", []],
                "obj": {"inner": "x", "n": {}},
            },
        )

    def test_keys_may_be_quoted_and_space_may_follow_separators(self):
        text = f"{Q}a b{Q}:1, \"c\":2,\n'd': [ 1 , 2 ] ,e :{Q}{Q} }}"
        self.assertEqual(
            model_output.gemma_arguments(text, Q),
            {"a b": 1, "c": 2, "d": [1, 2], "e": ""},
        )

    def test_empty_arguments_and_a_repeated_key_keeps_its_first(self):
        self.assertEqual(model_output.gemma_arguments("}", Q), {})
        self.assertEqual(model_output.gemma_arguments("a:1,a:2}", Q), {"a": 1})

    def test_text_that_is_not_the_notation_is_refused(self):
        for text in (
            "",
            "a:1",
            "a:1}}",
            "a:bare}",
            f"a:{Q}open}}",
            "a:01}",
            ":1}",
            "a:[1,}",
            "a:NaN}",
            "a:1e999}",
            "a,b:1}",
            "a{b:1}",
            "a[b:1}",
            "a b:1}",
            "a<b:1}",
            "\ud800:1}",
        ):
            with self.subTest(text=text):
                self.assertIsNone(model_output.gemma_arguments(text, Q))

    def test_arguments_nest_no_deeper_than_the_server_writes(self):
        # The object is level 1, so its value's lists reach level n + 1.
        depth = model_output.MAX_ARGUMENTS_DEPTH - 1
        deep = "a:" + "[" * depth + "]" * depth + "}"
        arguments = model_output.gemma_arguments(deep, Q)
        self.assertIsNotNone(arguments)
        self.assertTrue(model_output._arguments_object(json.dumps(arguments)))
        deeper = "a:" + "[" * (depth + 1) + "]" * (depth + 1) + "}"
        self.assertIsNone(model_output.gemma_arguments(deeper, Q))
        objects = "a:" + "{b:" * depth + "1" + "}" * depth + "}"
        self.assertIsNotNone(model_output.gemma_arguments(objects, Q))
        objects = "a:" + "{b:" * (depth + 1) + "1" + "}" * (depth + 1) + "}"
        self.assertIsNone(model_output.gemma_arguments(objects, Q))


class GemmaCallTests(unittest.TestCase):
    CALL = f"<|tool_call>call:weather{{city:{Q}Paris{Q},days:3}}<tool_call|>"

    def test_a_call_reads_as_json_arguments_in_any_chunking(self):
        for size in (None, 1, 2, 3, 7):
            with self.subTest(size=size):
                content, calls, events = project("Let me look." + self.CALL, size)
                self.assertEqual(content, "Let me look.")
                self.assertEqual(
                    [
                        (call["function"]["name"], call["function"]["arguments"])
                        for call in calls
                    ],
                    [("weather", '{"city":"Paris","days":3}')],
                )
                streamed = "".join(
                    value["function"].get("arguments", "")
                    for kind, value in events
                    if kind == "tool"
                )
                self.assertEqual(streamed, '{"city":"Paris","days":3}')

    def test_parallel_calls_with_text_between_and_no_arguments(self):
        text = (
            self.CALL
            + "\n"
            + f"<|tool_call>call:run{{code:{Q}print(1)\n{Q}}}<tool_call|>"
            + "<|tool_call>call:run{}<tool_call|>"
        )
        content, calls, _ = project(text, 5, streaming=True)
        self.assertEqual(content, "")
        self.assertEqual(
            [json.loads(c["function"]["arguments"]) for c in calls],
            [{"city": "Paris", "days": 3}, {"code": "print(1)\n"}, {}],
        )

    def test_an_undeclared_call_is_returned_and_an_unreadable_one_has_no_arguments(self):
        # A call of a tool the request did not declare is returned, as in
        # every dialect (test_returned_calls). Arguments that do not read are
        # {}, which the client refuses and the model corrects: text in the
        # call's place would end the agent's turn.
        content, calls, _ = project("x <|tool_call>call:nope{a:1}<tool_call|> y", 4)
        self.assertEqual([call["function"]["name"] for call in calls], ["nope"])
        text = "<|tool_call>call:weather{city:Paris}<tool_call|>"
        content, calls, _ = project("x " + text + " y", 4)
        self.assertEqual(content, "x  y")
        self.assertEqual(
            [(c["function"]["name"], c["function"]["arguments"]) for c in calls],
            [("weather", "{}")],
        )

    def test_near_calls_gemma_writes_are_recovered(self):
        # Shapes Gemma 4 26B-A4B wrote in agent loops (2026-12-11..15), each
        # of which a loop got back as text, ending its turn.
        cases = (
            # JSON's quotes and escapes around a string.
            ('run{code: "say \\"hi\\""}', "run", {"code": 'say "hi"'}),
            ('run{"code":"x"}', "run", {"code": "x"}),
            # Arguments wrapped in parentheses.
            ('run({code: "x"})', "run", {"code": "x"}),
            # A string closed by a backtick instead of the quote token.
            (f'run{{code:{Q}tool set a="b c"`}}', "run", {"code": 'tool set a="b c"'}),
            (f"run{{code:{Q}tool --grep `a|b`}}", "run", {"code": "tool --grep `a|b`"}),
            (f'run{{code:{Q}tool r4 "x"`\n', "run", {"code": 'tool r4 "x"'}),
            # A command line written as the call's name.
            (f'tool search "a b" -n 10{Q}}}', "tool", {}),
            ("tool search 'a' -n 5\n", "tool", {}),
            ("tool.py show X1", "tool.py", {}),
            # Arguments that are no object at all.
            ("run{code:<code>x</code>}", "run", {}),
            (f"run:code:{Q}x{Q}}}", "run", {}),
        )
        for body, name, arguments in cases:
            for size in (None, 3):
                with self.subTest(body=body, size=size):
                    text = "<|tool_call>call:" + body + "<tool_call|>"
                    content, calls, _ = project("Go." + text, size)
                    self.assertEqual(content, "Go.")
                    self.assertEqual(
                        [
                            (c["function"]["name"], json.loads(c["function"]["arguments"]))
                            for c in calls
                        ],
                        [(name, arguments)],
                    )

    def test_a_call_whose_string_may_end_elsewhere_has_no_arguments(self):
        # A lost quote leaves the string's end to be guessed. A call may run a
        # command, so a guess that could take in what is not the string's, or
        # leave out what is, refuses the call: the model writes it again.
        cases = (
            # What follows the string reads as further arguments.
            (f"run{{code:{Q}ls -la,timeout:120000}}", {}),
            (f"run{{code:{Q}ls -la`,timeout:120000}}", {}),
            (f"run{{code:{Q}cat <<E\nx\nE,timeout:1.5e3,background: true}}", {}),
            (f"run{{code:{Q}ls,options:{{all:true,depth:[1,2]}}}}", {}),
            (f'run{{code:{Q}ls,"label":"a b"}}', {}),
            # Another string's quotes are there, or a backtick opens this one.
            (f"run{{code:{Q}ls -la,path:{Q}/x{Q}}}", {}),
            (f"run{{code:`ls`,path:{Q}/x{Q}}}", {}),
            # The quote and the call's brace are both missing: the last brace
            # is the string's own.
            (f"run{{code:{Q}f() {{ ls; }}", {}),
            (f"run{{code:{Q}a {{ b }} c {{ d }}\n", {}),
            (f"run{{code:{Q}echo ${{HOME}} done", {}),
            # Inside a list or an object, their closes would join the string.
            (f"run{{edits:[{{old:{Q}a}}]}}", {}),
            (f"run{{edits:[{{old:{Q}a{Q}}},{{old:{Q}b}}]}}", {}),
            (f"run{{args:[{Q}a]}}", {}),
            # Only the last quote is missing: nothing else can be meant.
            (f"run{{code:{Q}f() {{ ls; }}}}", {"code": "f() { ls; }"}),
            (f'run{{code:{Q}{{"a":1,"b":[1,2]}}}}', {"code": '{"a":1,"b":[1,2]}'}),
            (f"run{{code:{Q}a, b: see c}}", {"code": "a, b: see c"}),
            (f"run{{path:{Q}/x{Q},code:{Q}ls", {"path": "/x", "code": "ls"}),
            # A backtick closed it: the brace that opens is the string's.
            (f"run{{code:{Q}echo {{`}}", {"code": "echo {"}),
        )
        for body, arguments in cases:
            for size in (None, 3):
                with self.subTest(body=body, size=size):
                    content, calls, _ = project(
                        "<|tool_call>call:" + body + "<tool_call|>", size
                    )
                    self.assertEqual(content, "")
                    self.assertEqual(
                        [
                            (c["function"]["name"], json.loads(c["function"]["arguments"]))
                            for c in calls
                        ],
                        [("run", arguments)],
                    )

    def test_a_call_the_output_ends_without_its_close_is_read(self):
        content, calls, _ = project(f'<|tool_call>call:tool search "a" -n 10\n{Q}', 4)
        self.assertEqual((content, [c["function"]["name"] for c in calls]), ("", ["tool"]))
        content, calls, _ = project(f"<|tool_call>call:run{{code:{Q}x{Q}}}", 4)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"code": "x"})

    def test_a_corrected_call_after_a_broken_one_is_its_own(self):
        # Gemma 4 opens a call again, inside the first, when it corrects one.
        text = (
            '<|tool_call>call:tool search "a" -n 10\n<channel|>'
            f"<|tool_call>call:run{{code:{Q}tool search a{Q}}}<tool_call|>"
        )
        for size in (None, 1, 5):
            with self.subTest(size=size):
                content, calls, _ = project(text, size, streaming=True)
                self.assertEqual(content, "")
                self.assertEqual(
                    [
                        (c["function"]["name"], json.loads(c["function"]["arguments"]))
                        for c in calls
                    ],
                    [("tool", {}), ("run", {"code": "tool search a"})],
                )

    def test_a_call_tag_inside_a_valid_call_s_string_stays_in_it(self):
        text = f"<|tool_call>call:run{{code:{Q}a <|tool_call>call:b{Q}}}<tool_call|>"
        content, calls, _ = project(text, 4)
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"code": "a <|tool_call>call:b"},
        )

    def test_a_call_opening_with_no_name_is_text(self):
        text = "x <|tool_call>call:{a:1}<tool_call|>"
        self.assertEqual(project(text, 4)[:2], (text, []))

    def test_a_cut_call_is_not_a_call(self):
        content, calls, _ = project("Hi" + self.CALL[:30], 3, incomplete=True)
        self.assertEqual((content, calls), ("Hi", []))

    def test_without_tools_a_call_is_text(self):
        projector = model_output.StreamingToolCallProjector(
            None, "test", syntax=GEMMA4_CALL, think_close=GEMMA4.think_close
        )
        events = projector.put(self.CALL)
        content, calls, owed = projector.finish(False)
        self.assertEqual((content, calls), (self.CALL, []))
        self.assertEqual(
            "".join(v for k, v in events + owed if k == "content"), self.CALL
        )


class GemmaReasoningTests(unittest.TestCase):
    def test_the_channel_the_model_opens_is_its_reasoning(self):
        text = "<|channel>thought\nCheck it.<channel|>The answer."
        for size in (None, 1, 4):
            with self.subTest(size=size):
                self.assertEqual(
                    split(text, size=size),
                    {"reasoning_content": "Check it.", "content": "The answer."},
                )

    def test_without_the_channel_all_is_the_answer(self):
        self.assertEqual(split("Just text.", size=2), {"content": "Just text."})
        self.assertEqual(
            split("<|channel>other", size=3), {"content": "<|channel>other"}
        )

    def test_a_generation_that_starts_in_the_channel(self):
        self.assertEqual(
            split("Hmm.<channel|>Done.", thinking=True, size=2),
            {"reasoning_content": "Hmm.", "content": "Done."},
        )

    def test_a_call_after_the_reasoning_is_the_answer_s(self):
        call = GemmaCallTests.CALL
        self.assertEqual(
            split("<|channel>thought\nNeed weather.<channel|>" + call, size=5),
            {"reasoning_content": "Need weather.", "content": call},
        )


class GemmaRoundTripTests(unittest.TestCase):
    """A reply the server returned renders back into the next prompt as the
    model wrote it after its generation prompt, by the model's template."""

    ASK = {"role": "user", "content": "Plan a walk in the park."}
    RESULT = {"role": "tool", "tool_call_id": "c0", "content": "dry"}

    @classmethod
    def setUpClass(cls):
        from transformers import PreTrainedTokenizerFast

        cls.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=fixtures.byte_backend({0: "hello"})
        )

    def render(self, messages, separator=GEMMA4.template_think_separator):
        normalized = template_messages(
            normalize_messages(messages, vision=False, think_separator=separator)
        )
        return self.tokenizer.apply_chat_template(
            normalized,
            chat_template=TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

    def returned(self, prompt, generated):
        """The assistant message a client sends back for `generated`."""
        parts = split(generated, thinking=prompt.endswith(GEMMA4.think_open))
        content, calls, _ = project(parts.get("content", ""))
        message = {"role": "assistant", "content": content}
        if "reasoning_content" in parts:
            message["reasoning_content"] = parts["reasoning_content"]
        if calls:
            message["tool_calls"] = [{**call, "id": "c0"} for call in calls]
        return message

    def assert_round_trip(self, history, generated, after=()):
        prompt = self.render(history)
        sent = self.returned(prompt, generated)
        messages = [*history, sent, *after]
        self.assertTrue(self.render(messages).startswith(prompt + generated))
        # Rendered as the client sent it, it holds one line break more.
        self.assertFalse(self.render(messages, "").startswith(prompt + generated))

    def test_reasoning_and_a_call_render_as_written(self):
        for newlines in (1, 2, 3):
            with self.subTest(newlines=newlines):
                self.assert_round_trip(
                    [self.ASK],
                    "<|channel>thought\nCheck the sky first."
                    + "\n" * newlines
                    + "<channel|>"
                    + GemmaCallTests.CALL,
                    after=[self.RESULT],
                )

    def test_reasoning_and_an_answer_render_as_written(self):
        first = self.returned(
            "", "<|channel>thought\nAsk.\n\n<channel|>" + GemmaCallTests.CALL
        )
        for newlines in (1, 2, 3):
            with self.subTest(newlines=newlines):
                self.assert_round_trip(
                    [self.ASK, first, self.RESULT],
                    "Dry, so go." + "\n" * newlines + "<channel|>Take the long path.",
                )

    def test_reasoning_without_the_separator_is_kept(self):
        for reasoning in ("Ends here.", "Ends here.\n", " \n"):
            with self.subTest(reasoning=reasoning):
                message = {
                    "role": "assistant",
                    "content": "Ok.",
                    "reasoning_content": reasoning,
                }
                kept = normalize_messages([self.ASK, message], vision=False)
                self.assertEqual(kept[1]["reasoning_content"], reasoning)
                dropped = normalize_messages(
                    [self.ASK, message], vision=False, think_separator="\n"
                )
                self.assertEqual(
                    dropped[1]["reasoning_content"], reasoning.removesuffix("\n")
                )


class GemmaFormatTests(unittest.TestCase):
    def test_the_format_is_gemma_s_and_others_keep_their_defaults(self):
        self.assertEqual(GEMMA4.call_syntax.call_open, "<|tool_call>call:")
        self.assertFalse(GEMMA4.prompt_switches_reasoning)
        self.assertTrue(GEMMA4.reasoning_switch)
        self.assertEqual(GEMMA4.template_think_separator, "\n")
        for chat_format in (QWEN, FLINT, INKLING2):
            with self.subTest(chat_format=chat_format.stop_tokens):
                self.assertEqual(chat_format.template_think_close, "</think>")
                self.assertEqual(chat_format.template_think_separator, "")
                self.assertFalse(chat_format.generation_prompt_varies)

    def test_a_gemma_syntax_states_its_string_delimiter_and_header_close(self):
        fields = dict(
            name_open="call:",
            key_open="",
            key_close="",
            value_open="",
            value_close="",
            arguments_close="",
            tags_are_tokens=False,
            arguments="gemma",
        )
        with self.assertRaises(ValueError):
            ToolCallSyntax(name_close="{", **fields)
        with self.assertRaises(ValueError):
            ToolCallSyntax(name_close="", string_quote=Q, **fields)
        with self.assertRaises(ValueError):
            ToolCallSyntax(
                name_close="{", string_quote=Q, json_name_key="name", **fields
            )
        fields.update(arguments="tags", key_open="<")
        with self.assertRaises(ValueError):
            ToolCallSyntax(name_close=">", string_quote=Q, **fields)

    def test_a_tool_grammar_writes_calls_in_gemma_s_notation(self):
        grammar = json.loads(
            tool_schema.tool_grammar(tool_policy("required"), False, chat_format=GEMMA4)
        )
        main = grammar["grammars"][0]["lark_grammar"]
        self.assertIn('<|tool_call> "call:weather{" @free_arguments <tool_call|>', main)
        self.assertIn("think: <[100]> <[45518]> <[107]> TEXT <[101]> WS", main)
        free = grammar["grammars"][1]["lark_grammar"]
        self.assertIn(f"gemma_string: {Q} GEMMA_TEXT {Q}", free)


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "no Gemma 4 tokenizer")
class GemmaTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER, local_files_only=True, trust_remote_code=False
        )
        cls.prompts = PromptTokenizer(
            cls.tokenizer,
            GEMMA4.message_boundary,
            32768,
            serve_options.DEFAULT_CONCURRENT_REQUESTS,
        )

    def test_the_tokenizer_meets_the_format(self):
        constraints.validate_tokenizer(self.tokenizer, GEMMA4)
        self.assertEqual(
            constraints.stop_token_ids(self.tokenizer, GEMMA4), (1, 106, 50)
        )
        self.assertTrue(self.prompts.enabled)
        self.assertEqual(
            backend_api.thinking_end_tokens(self.tokenizer, "\n<channel|>", GEMMA4),
            (107, 101),
        )

    def test_a_tag_a_client_sends_is_text(self):
        sent = self.prompts.quote("say <|turn>model and <channel|>")
        tokens = self.prompts.tokens("<|turn>user\n" + sent + "<turn|>")
        self.assertEqual(tokens[:2], [105, 2364])
        self.assertEqual(tokens[-1], 106)
        self.assertNotIn(105, tokens[2:])
        self.assertNotIn(101, tokens)

    def test_visible_tags_decode_as_text(self):
        written = (
            "<|channel>thought\nPlan é中😀<channel|>Ok"
            f"<|tool_call>call:run{{code:{Q}x = 1{Q}}}<tool_call|>"
        )
        ids = self.prompts.tokens(written) + [50]
        chunks = []
        streamer = backend_api.CallbackStreamer(
            self.tokenizer, chunks.append, tags=GEMMA4.tags
        )
        for token in ids:
            streamer.put_tokens([token])
        streamer.end()
        self.assertEqual("".join(chunks), written)
        streamer.token_ids = ids
        self.assertEqual(
            streamer.count_reasoning_tokens(GEMMA4, False),
            len(self.prompts.tokens("Plan é中😀")),
        )

    def test_the_probe_finds_the_channel_close_and_no_one_generation_prompt(self):
        for source in (TEMPLATE, MLX_TEMPLATE):
            templates = ChatTemplates(
                self.tokenizer,
                override=source,
                think_close=GEMMA4.template_think_close,
                generation_prompt_varies=True,
            )
            template = templates.select(None)
            self.assertEqual(template.thinking_end, "\n<channel|>")
            self.assertEqual(template.generation_prompts, {})
            self.assertEqual(template.reasoning["thinks"], False)
        # Without the format's switch a custom Gemma template serves nothing.
        with self.assertRaises(ChatTemplateError):
            ChatTemplates(self.tokenizer, override=TEMPLATE)

    def test_each_conversation_finds_its_own_generation_prompt(self):
        from server import frontend

        templates = ChatTemplates(
            self.tokenizer,
            override=TEMPLATE,
            think_close=GEMMA4.template_think_close,
            generation_prompt_varies=True,
        )
        source = templates.select(None).source
        host = SimpleNamespace(
            tokenizer=self.tokenizer,
            prompt_tokenizer=self.prompts,
            latencies=LatencyMetrics(),
        )
        host._apply_chat_template = frontend.Frontend._apply_chat_template.__get__(host)
        ask = [{"role": "user", "content": "Hi"}]
        call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run", "arguments": {"code": "1"}},
                }
            ],
        }
        result = {"role": "tool", "tool_call_id": "c1", "content": "1"}
        cases = (
            (ask, False, "<|turn>model\n<|channel>thought\n<channel|>", False),
            (ask, True, "<|turn>model\n", False),
            ([*ask, call, result], False, "", False),
            ([*ask, call, result], True, "<|channel>thought\n", True),
        )
        for messages, thinking, expected, starts_in_reasoning in cases:
            with self.subTest(messages=len(messages), thinking=thinking):
                options = template_options(
                    reasoning_effort=None,
                    preserve_thinking=None,
                    tools=None,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                )
                rendered, _ = host._apply_chat_template(messages, source, options)
                tokens = self.prompts.encode(rendered)
                probed = frontend.Frontend._conversation_generation_prompt(
                    host, messages, source, options, rendered
                )
                self.assertEqual(probed[0], expected)
                self.assertEqual(
                    frontend._generation_prompt(probed, rendered, tokens, GEMMA4),
                    (starts_in_reasoning, len(probed[1])),
                )

    def test_a_returned_reply_renders_back_as_its_tokens(self):
        from contextlib import nullcontext

        app = fixtures.make_frontend(
            self.tokenizer,
            None,
            "test-model",
            4096,
            10,
            2,
            vision=False,
            chat_format=GEMMA4,
            chat_templates=ChatTemplates(
                self.tokenizer,
                override=TEMPLATE,
                think_close=GEMMA4.template_think_close,
                generation_prompt_varies=True,
            ),
        )

        def tokens(messages):
            body = {
                "messages": messages,
                "tools": [
                    {"type": "function", "function": {"name": name, "parameters": s}}
                    for name, s in SCHEMAS.items()
                ],
                "chat_template_kwargs": {"enable_thinking": True},
            }
            prompt = app._prepare_prompt(
                body, None, deadline=fixtures.FOREVER, without_slot=nullcontext
            )
            return app._render_prompt(prompt, float("inf"), 0).tokens

        ask = {"role": "user", "content": "Is it warm in Paris?"}
        before = tokens([ask])
        for newlines in (1, 2, 3):
            reasoning = "Look it up." + "\n" * newlines
            written = self.prompts.tokens(
                f"<|channel>thought\n{reasoning}<channel|>{GemmaCallTests.CALL}"
            )
            with self.subTest(newlines=newlines):
                call = {
                    "id": "c0",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": '{"city":"Paris","days":3}',
                    },
                }
                after = tokens(
                    [
                        ask,
                        {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": reasoning,
                            "tool_calls": [call],
                        },
                        {"role": "tool", "tool_call_id": "c0", "content": "warm"},
                    ]
                )
                self.assertEqual(
                    list(after[: len(before) + len(written)]), [*before, *written]
                )
                self.assertIn([107, 108, 109][newlines - 1], written)

    def test_the_grammar_compiles_and_accepts_a_call(self):
        from llguidance import LLMatcher

        table = constraints.ConstraintFactory.table(
            self.tokenizer, GEMMA4, len(self.tokenizer.get_vocab())
        )
        grammar = tool_schema.tool_grammar(
            tool_policy("required"), False, chat_format=GEMMA4
        )
        self.assertEqual(LLMatcher.validate_grammar(grammar, table), "")
        matcher = LLMatcher(table, grammar, log_level=0)
        self.assertFalse(matcher.is_error(), matcher.get_error())
        output = (
            "<|channel>thought\nok<channel|>"
            f"<|tool_call>call:weather{{city:{Q}Paris{Q},days:3,x:[1,{{y:null}}]}}"
            "<tool_call|>"
        )
        ids = self.prompts.tokens(output) + [50]
        self.assertTrue(matcher.consume_tokens(ids), matcher.get_error())
        self.assertTrue(matcher.is_accepting())


if __name__ == "__main__":
    unittest.main()
