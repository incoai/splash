import copy
import gc
import json
import tempfile
import time
import unittest
import weakref
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

from jinja2 import TemplateError
from transformers import PreTrainedTokenizerFast

from dev.tests import server_fixtures as fixtures
from server import chat_messages, chat_templates
from server.chat_format import FLINT, QWEN, REASONING_EFFORTS
from server.chat_templates import (
    IN_PLACE,
    LATER_SYSTEM_UNSUPPORTED,
    NATIVE,
    PATCHED,
    TOP_LEVEL,
    UNSUPPORTED,
    ChatTemplateError,
    ChatTemplates,
    read_template_file,
    template_options,
)
from server.dialects import anthropic as anthropic_dialect
from server.dialects import responses as responses_dialect
from server.dialects import scoring
from server.errors import APIError

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/chat_templates"
UPSTREAM = ("qwen36", "qwen38", "qwen36_gguf", "qwen38_gguf")
# How each unmodified upstream template treats a later system message.
ORIGINAL = {
    "qwen36": chat_templates.REJECTS,
    "qwen38": chat_templates.REJECTS,
    "qwen36_gguf": chat_templates.DROPS,
    "qwen38_gguf": chat_templates.REJECTS,
}
TOOLS = [
    fixtures.function_tool(
        "read_file",
        description="Read a file.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    ),
    fixtures.function_tool("list", parameters={}),
]
# Normalized as request preparation leaves them: one leading system message.
AGENT_TURNS = [
    {"role": "system", "content": "You are a coding agent.\n\nWork in /repo."},
    {"role": "user", "content": "Fix the failing test"},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Read the test first.",
        "tool_calls": [fixtures.tool_call("read_file", {"path": "t.py"}, "call_1")],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "def test(): ..."},
    {"role": "system", "content": "Approval mode changed: never ask."},
    {"role": "user", "content": "Continue"},
]


def source(name):
    return (FIXTURES / f"{name}.jinja").read_text()


def replaced(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# Qwen3.6's template with the system prompt in a turn of its own after the tools'.
QWEN36_PROMPT_APART = replaced(
    source("qwen36"),
    "    {%- if messages[0].role == 'system' %}\n"
    "        {%- set content = render_content(messages[0].content, false, true)|trim %}\n"
    "        {%- if content %}\n"
    "            {{- '\\n\\n' + content }}\n"
    "        {%- endif %}\n"
    "    {%- endif %}\n"
    "    {{- '<|im_end|>\\n' }}\n"
    "{%- else %}\n",
    "    {{- '<|im_end|>\\n' }}\n{%- endif %}\n{%- if true %}\n",
)
# Flint's template with its tools block opening with the system prompt.
FLINT_PROMPT_IN_BLOCK = replaced(
    source("flint"),
    "{%- if tools %}<|system|>\n",
    "{%- if tools %}<|system|>"
    "{{ messages[0].content if messages[0].role == 'system' else '' }}\n",
)


# Nex-N2.5's: thinking unless reasoning_effort is "none", without enable_thinking.
BY_EFFORT = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if reasoning_effort == 'none' %}<think>\n\n</think>\n\n"
    "{% else %}<think>{% endif %}{% endif %}"
)


def tokenizer(template):
    result = PreTrainedTokenizerFast(
        tokenizer_object=fixtures.byte_backend({0: "hello"})
    )
    result.chat_template = template
    return result


def chat_tokenizer(template, *special):
    """As Qwen's, it encodes `assistant` and a blank line as one token each."""
    return fixtures.bpe_tokenizer(
        "assistant\n\n", special, ("<think>", "</think>"), template
    )


def chat_frontend(template, **options):
    """A frontend over chat_tokenizer(template) with Qwen's turn tokens."""
    return fixtures.make_frontend(
        chat_tokenizer(template, "<|im_start|>", "<|im_end|>"), **options
    )


def render(template_tokenizer, messages, template=None, **options):
    return template_tokenizer.apply_chat_template(
        messages,
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
        **options,
    )


def variants(name):
    """Changes to an upstream template that keep what it renders."""
    text = source(name)
    yield "space after endmacro", text.replace("{%- endmacro %}", "{%- endmacro %} ", 1)
    yield "trailing newlines", text + "\n\n"
    yield "CRLF line endings", text.replace("\n", "\r\n")
    yield "single line", "".join(line.strip() for line in text.split("\n"))
    # A dict literal ends in "}}" inside an expression.
    loop = "{%- for message in messages %}"
    yield (
        "nested dict literal",
        text.replace(
            loop, loop + "{{- {'a': {'b': ''}}['a']['b'] ~ '{% if x %}' if false }}", 1
        ),
    )
    raise_tag = "{{- raise_exception('System message must be at the beginning.') }}"
    if raise_tag in text:
        yield (
            "reformatted raise",
            text.replace(
                raise_tag,
                '{{-   raise_exception( "System message must be at the beginning." )   -}}',
            ),
        )
        yield (
            "reworded raise",
            text.replace(
                raise_tag, "{{- raise_exception('Put system messages first.') }}"
            ),
        )
    end, tool = "{{- '<|im_end|>\\n' }}", '\n    {%- elif message.role == "tool" %}'
    assistant = '{%- elif message.role == "assistant" %}'
    assert end + tool in text and assistant in text, name
    yield (
        "generation block",
        text.replace(
            end + tool, "{%- generation %}" + end + "{%- endgeneration %}" + tool, 1
        ),
    )
    yield (
        "continue statement",
        text.replace(
            assistant,
            '{%- elif message.role == "ignored" %}{%- continue %}' + assistant,
            1,
        ),
    )
    skip = '{%- if loop.index0 >= num_sys and message.role != "system" and message.role != "developer" %}'
    if skip in text:
        yield (
            "reformatted skip",
            text.replace(
                skip,
                "{%-if loop.index0>=num_sys and message['role']!='system' "
                "and message.role != 'developer'-%}",
            ),
        )


class ChatTemplateProbeTests(unittest.TestCase):
    def test_upstream_templates_are_classified_and_patched(self):
        for name in UPSTREAM:
            with self.subTest(name=name):
                templates = ChatTemplates(tokenizer(source(name)))
                chosen = templates.select(None)
                self.assertEqual(chosen.original, ORIGINAL[name])
                self.assertEqual(chosen.later_system, PATCHED)
                self.assertEqual(
                    templates.status(),
                    {"later_system": PATCHED, "later_tools": TOP_LEVEL},
                )
                # This tokenizer reads any text as one token.
                self.assertEqual(
                    templates.describe(),
                    "patched to render later system messages in place "
                    f"(the original template {ORIGINAL[name]} them), "
                    "declares later tools with the top-level tools, "
                    "generation prompt 1 token",
                )

    def test_the_close_of_thinking_is_probed(self):
        # The close a thinking budget ends with by default.
        for name, close in (
            ("qwen36", "\n</think>"),
            ("qwen36_gguf", "\n</think>"),
            ("qwen38", "\n</think>"),
            ("qwen38_gguf", "\n</think>"),
            ("qwen4", "</think>"),
            ("qwen4_gguf", "</think>"),
            ("flint", "</think>"),
        ):
            with self.subTest(name=name):
                templates = ChatTemplates(tokenizer(source(name)))
                self.assertEqual(templates.select(None).thinking_end, close)
        # Whatever the template writes there.
        written = BY_EFFORT.replace(
            "{{ m.content }}",
            "{% if m.reasoning_content %}<think>{{ m.reasoning_content }} Done.\n"
            "</think>{% endif %}{{ m.content }}",
        )
        self.assertEqual(
            ChatTemplates(tokenizer(written)).select(None).thinking_end,
            " Done.\n</think>",
        )
        self.assertIsNone(ChatTemplates(tokenizer(BY_EFFORT)).select(None).thinking_end)

    def test_a_template_that_frames_each_text_part_is_found(self):
        # Inkling 2's parts are messages, Qwen's joined, Flint's text alone.
        for name, frames in (
            *((name, False) for name in UPSTREAM),
            ("flint", False),
            ("inkling2", True),
        ):
            with self.subTest(name=name):
                templates = ChatTemplates(
                    tokenizer(source(name)), opens_own_message=name == "inkling2"
                )
                self.assertIs(templates.frames_text_parts, frames)

    def test_original_templates_reject_or_drop_what_the_patch_renders(self):
        for name in UPSTREAM:
            with self.subTest(name=name):
                upstream = tokenizer(source(name))
                if ORIGINAL[name] == chat_templates.REJECTS:
                    with self.assertRaises(TemplateError):
                        render(upstream, AGENT_TURNS)
                else:
                    self.assertNotIn("Approval mode", render(upstream, AGENT_TURNS))

    def test_later_system_message_renders_in_place_as_a_system_turn(self):
        for name in UPSTREAM:
            upstream = tokenizer(source(name))
            patched = ChatTemplates(upstream).select(TOOLS).source
            for options in (
                {},
                {"tools": TOOLS},
                {"enable_thinking": False},
                {"enable_thinking": True, "reasoning_effort": "low"},
                {"preserve_thinking": True},
            ):
                with self.subTest(name=name, options=options):
                    messages = copy.deepcopy(AGENT_TURNS)
                    rendered = render(upstream, messages, patched, **options)
                    self.assertIn(
                        "</tool_response><|im_end|>\n"
                        "<|im_start|>system\nApproval mode changed: never ask."
                        "<|im_end|>\n<|im_start|>user\nContinue<|im_end|>\n",
                        rendered,
                    )
                    self.assertEqual(rendered.count("Approval mode"), 1)
                    self.assertEqual(messages, AGENT_TURNS)
            self.assertEqual(upstream.chat_template, source(name))

    def test_consecutive_later_system_messages_each_render_in_place(self):
        messages = [
            {"role": "system", "content": "Original instructions"},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "system", "content": "New instructions"},
            {"role": "system", "content": "More instructions"},
            {"role": "user", "content": "Next question"},
        ]
        for name in UPSTREAM:
            with self.subTest(name=name):
                upstream = tokenizer(source(name))
                patched = ChatTemplates(upstream).select(None).source
                self.assertIn(
                    "First answer<|im_end|>\n"
                    "<|im_start|>system\nNew instructions<|im_end|>\n"
                    "<|im_start|>system\nMore instructions<|im_end|>\n"
                    "<|im_start|>user\nNext question",
                    render(upstream, messages, patched),
                )

    def test_ordinary_conversations_render_byte_identically(self):
        image = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
            ],
        }
        two_calls = copy.deepcopy(AGENT_TURNS[2])
        two_calls["tool_calls"].append(
            {"type": "function", "function": {"name": "list", "arguments": {}}}
        )
        conversations = (
            AGENT_TURNS[:2],
            AGENT_TURNS[:4],
            [*AGENT_TURNS[:4], {"role": "assistant", "content": "Done"}, image],
            [AGENT_TURNS[1], two_calls, AGENT_TURNS[3], AGENT_TURNS[3]],
            [image, {"role": "assistant", "content": "<think>\nx\n</think>\n\nSame"}],
        )
        for name in UPSTREAM:
            upstream = tokenizer(source(name))
            patched = ChatTemplates(upstream).select(None).source
            for messages in conversations:
                for options in (
                    {},
                    {"tools": TOOLS},
                    {"enable_thinking": False},
                    {"enable_thinking": True, "reasoning_effort": "medium"},
                    {"preserve_thinking": False},
                    {"add_generation_prompt": False},
                ):
                    with self.subTest(name=name, messages=messages, options=options):
                        expected = upstream.apply_chat_template(
                            messages, tokenize=False, **options
                        )
                        self.assertEqual(
                            upstream.apply_chat_template(
                                messages,
                                chat_template=patched,
                                tokenize=False,
                                **options,
                            ),
                            expected,
                        )

    def test_template_variants_are_patched_at_the_same_construct(self):
        for name in UPSTREAM:
            for variant, text in variants(name):
                with self.subTest(name=name, variant=variant):
                    chosen = ChatTemplates(tokenizer(text)).select(None)
                    self.assertEqual(chosen.later_system, PATCHED)
                    upstream = tokenizer(text)
                    self.assertIn(
                        "<|im_start|>system\nApproval mode changed: never ask."
                        "<|im_end|>\n<|im_start|>user\nContinue",
                        render(upstream, AGENT_TURNS, chosen.source),
                    )
                    self.assertEqual(
                        render(upstream, AGENT_TURNS[:4], chosen.source),
                        render(upstream, AGENT_TURNS[:4]),
                    )

    def test_templates_without_the_construct_are_unsupported(self):
        chatml = (
            "{{- '<|im_start|>' + message.role + '\\n' + message.content"
            " + '<|im_end|>\\n' }}"
        )
        cases = {
            # The check lives outside the message loop.
            "rejects before the loop": (
                "{%- for message in messages[1:] %}{%- if message.role == 'system' %}"
                "{{- raise_exception('System message must be at the beginning.') }}"
                "{%- endif %}{%- endfor %}"
                "{%- for message in messages %}" + chatml + "{%- endfor %}"
            ),
            # A filtered loop drops system messages, with no condition to patch.
            "drops by loop filter": (
                "{%- if messages[0].role == 'system' %}"
                "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
                "{%- endif %}"
                "{%- for message in messages if message.role != 'system' %}"
                + chatml
                + "{%- endfor %}"
            ),
            # Moves every system message to the front.
            "misplaces": (
                "{%- for message in messages if message.role == 'system' %}"
                + chatml
                + "{%- endfor %}"
                "{%- for message in messages if message.role != 'system' %}"
                + chatml
                + "{%- endfor %}"
            ),
            "unbalanced": source("qwen36").replace("{%- endmacro %}", "", 1),
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                chosen = ChatTemplates(tokenizer(text)).select(None)
                self.assertEqual(
                    (chosen.later_system, chosen.source), (UNSUPPORTED, text)
                )

    def test_patch_that_changes_ordinary_conversations_is_not_kept(self):
        # Tool results share the rejecting branch, whose raise would render them.
        text = source("qwen36").replace(
            '{%- if message.role == "system" %}',
            '{%- if message.role == "system" or message.role == "tool" %}',
            1,
        )
        upstream = tokenizer(text)
        with self.assertRaises(TemplateError):
            render(upstream, AGENT_TURNS[:4])
        patch = chat_templates._patch(
            chat_templates._renderer(upstream), text, chat_templates.REJECTS
        )
        # The patch alone renders the later system message...
        self.assertIn(
            "<|im_start|>system\nApproval",
            render(upstream, [*AGENT_TURNS[:2], *AGENT_TURNS[4:]], patch),
        )
        # ...but verification sees the tool result it would change.
        chosen = ChatTemplates(upstream).select(None)
        self.assertEqual((chosen.later_system, chosen.source), (UNSUPPORTED, text))

    def test_patch_is_verified_under_every_reasoning_effort(self):
        # The guard raises for the leading system message too under one effort.
        guard = "{%- if not loop.first %}"
        for effort in REASONING_EFFORTS:
            text = source("qwen36").replace(
                guard, f"{{%- if not loop.first or reasoning_effort == '{effort}' %}}"
            )
            with self.subTest(effort=effort):
                chosen = ChatTemplates(tokenizer(text)).select(None)
                self.assertEqual(
                    (chosen.later_system, chosen.source), (UNSUPPORTED, text)
                )

    def test_later_tools_are_declared_in_place_where_the_copied_block_adds_only_them(
        self,
    ):
        """Inkling 2's and Flint's blocks declare the tools alone."""
        for name, text, later_tools in (
            ("inkling2", source("inkling2"), IN_PLACE),
            ("flint", source("flint"), IN_PLACE),
            *((name, source(name), TOP_LEVEL) for name in UPSTREAM),
            ("qwen36, system prompt apart", QWEN36_PROMPT_APART, IN_PLACE),
            ("flint, block writes the system prompt", FLINT_PROMPT_IN_BLOCK, TOP_LEVEL),
        ):
            with self.subTest(name=name):
                templates = ChatTemplates(tokenizer(text))
                self.assertEqual(templates.status()["later_tools"], later_tools)
                self.assertIn(
                    "declares later tools in place"
                    if later_tools == IN_PLACE
                    else "declares later tools with the top-level tools",
                    templates.describe(),
                )

    def test_a_tokenizer_on_disk_reports_its_templates_reasoning(self):
        """None for a family whose requests' effort reaches no model."""
        with tempfile.TemporaryDirectory() as directory:
            tokenizer(source("qwen38")).save_pretrained(directory)
            self.assertEqual(
                chat_templates.tokenizer_reasoning(directory, QWEN),
                {
                    "thinks": True,
                    "efforts": ["low", "medium", "xhigh"],
                    "default": "xhigh",
                    "off": True,
                },
            )
        self.assertEqual(
            chat_templates.tokenizer_reasoning("/nowhere", FLINT),
            {"thinks": None, "efforts": [], "default": None, "off": False},
        )

    def test_reasoning_names_the_efforts_a_template_tells_apart(self):
        """The server's default effort stands in for the template's."""
        levels = {
            "thinks": True,
            "efforts": ["low", "medium", "xhigh"],
            "default": "xhigh",
            "off": True,
        }
        switch = {"thinks": True, "efforts": [], "default": None, "off": True}
        qwen4 = {**levels, "efforts": ["low", "high", "xhigh"], "default": "high"}
        for name, reasoning in (
            ("qwen36", switch),
            ("qwen36_gguf", switch),
            ("qwen38", levels),
            ("qwen38_gguf", levels),
            ("qwen4", qwen4),
            ("qwen4_gguf", qwen4),
        ):
            with self.subTest(name=name):
                template = ChatTemplates(tokenizer(source(name))).select(None)
                self.assertEqual(template.reasoning, reasoning)
        plain = (
            "{% for m in messages %}{{ m.content }}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        self.assertEqual(
            ChatTemplates(chat_tokenizer(plain)).select(None).reasoning,
            {**switch, "thinks": False},
        )
        rejecting = (
            "{% set effort = reasoning_effort | default('high') %}"
            "{% if effort not in ('none', 'low', 'high') %}"
            "{{ raise_exception('Unsupported effort ' + effort) }}{% endif %}"
            "{% for m in messages %}{{ m.content }}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if effort != 'none' %}<think>{{ effort }}{% endif %}{% endif %}"
        )
        two = {**levels, "efforts": ["low", "high"], "default": "high"}
        self.assertEqual(
            ChatTemplates(chat_tokenizer(rejecting)).select(None).reasoning, two
        )
        # One that tells none as low cannot turn the thinking off, whichever is its default.
        always = rejecting.replace(
            "{% if effort != 'none' %}<think>{{ effort }}{% endif %}",
            "<think>{{ 'low' if effort == 'none' else effort }}",
        )
        for default in ("high", "low"):
            with self.subTest(default=default):
                template = always.replace("default('high')", f"default('{default}')")
                self.assertEqual(
                    ChatTemplates(chat_tokenizer(template)).select(None).reasoning,
                    {**two, "default": default, "off": False},
                )
        for effort, reasoning in (
            ("medium", {**levels, "default": "medium"}),
            ("high", {**levels, "default": "xhigh"}),
            ("minimal", {**levels, "default": "low"}),
            ("none", {**levels, "thinks": False, "default": None}),
        ):
            with self.subTest(effort=effort):
                frontend = fixtures.make_frontend(
                    tokenizer(source("qwen38")), default_reasoning_effort=effort
                )
                self.assertEqual(frontend.reasoning, reasoning)

    def test_every_effort_renders_on_qwen4_s_templates(self):
        """Qwen4's take low, high, xhigh and off; Qwen3.8's medium too."""
        told = {
            "none": "off",
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh",
            "max": "xhigh",
        }
        self.assertEqual(set(told), set(REASONING_EFFORTS))
        ask = [{"role": "user", "content": "Hi"}]

        def rendered(name, effort):
            options = template_options(
                reasoning_effort=effort,
                preserve_thinking=None,
                tools=None,
                add_generation_prompt=True,
            )
            return chat_templates.render_chat_template(
                tokenizer(source(name)), ask, {**options, "tokenize": False}
            )

        for name in ("qwen4", "qwen4_gguf"):
            for effort, level in told.items():
                with self.subTest(name=name, effort=effort):
                    text, alias = rendered(name, effort)
                    self.assertIn(f"Reasoning effort is set to {level}.", text)
                    self.assertTrue(
                        text.endswith(
                            "<|im_start|>assistant\n<think>"
                            + ("</think>" if level == "off" else "")
                        )
                    )
                    self.assertEqual(alias, None if level in (effort, "off") else level)
        medium, medium_alias = rendered("qwen38", "medium")
        self.assertIsNone(medium_alias)
        self.assertNotEqual(medium, rendered("qwen38", "high")[0])

    def test_qwen4_renders_later_system_messages_and_tool_results_in_place(self):
        """The copy mlx-community ships, with CRLF line ends, too."""
        for name in ("qwen4", "qwen4_gguf"):
            with self.subTest(name=name):
                templates = ChatTemplates(tokenizer(source(name)))
                self.assertEqual(
                    templates.status(),
                    {"later_system": NATIVE, "later_tools": TOP_LEVEL},
                )
                rendered = render(tokenizer(source(name)), AGENT_TURNS)
                self.assertIn(
                    "<|im_start|>tool\ndef test(): ...\n<|im_end|>\n"
                    "<|im_start|>system\nApproval mode changed: never ask.<|im_end|>\n"
                    "<|im_start|>user\nContinue<|im_end|>",
                    rendered,
                )
        crlf = source("qwen4").replace("\n", "\r\n")
        self.assertEqual(
            render(tokenizer(crlf), AGENT_TURNS),
            render(tokenizer(source("qwen4")), AGENT_TURNS),
        )

    def test_named_templates_are_probed_and_selected_like_the_tokenizer(self):
        native = (
            "{%- for message in messages %}{{- message.role + ': ' + message.content"
            " + '\\n' }}{%- endfor %}"
        )
        upstream = tokenizer({"default": native, "tool_use": source("qwen36")})
        templates = ChatTemplates(upstream)
        self.assertEqual(templates.select(None).later_system, NATIVE)
        self.assertEqual(templates.select(TOOLS).later_system, PATCHED)
        self.assertEqual(
            templates.status(),
            {
                "later_system": {"default": NATIVE, "tool_use": PATCHED},
                "later_tools": {"default": TOP_LEVEL, "tool_use": TOP_LEVEL},
            },
        )
        self.assertEqual(
            templates.describe(),
            "default renders later system messages in place, declares later "
            "tools with the top-level tools, generation prompt unknown · tool_use "
            "patched to render later system messages in place (the original "
            "template rejects them), declares later tools with the top-level "
            "tools, generation prompt 1 token",
        )
        for defined, message in (
            (None, "defines no chat template"),
            ("", "defines no chat template"),
            ({"tool_use": native}, "have no default"),
        ):
            with (
                self.subTest(defined=defined),
                self.assertRaisesRegex(ChatTemplateError, message),
            ):
                ChatTemplates(tokenizer(defined))


class ChatTemplateFrontendTests(unittest.TestCase):
    class OffsetTokenizer(fixtures.TemplateTokenizer):
        def __call__(self, text, **kwargs):
            return self.renderer(text, **kwargs)

    def harness(self, template, runtime=None):
        harness = fixtures.Harness(
            runtime or fixtures.FakeRuntime(), tokenizer=self.OffsetTokenizer(template)
        )
        self.addCleanup(harness.close)
        return harness

    def post(self, harness, path, body, status=200):
        code, _, payload = harness.request(
            "POST", path, {"model": "test-model", **body}
        )
        self.assertEqual(code, status, payload)
        return json.loads(payload)

    def test_continue_final_message(self):
        runtime = fixtures.FakeRuntime(
            fixtures.Plan([[4]]), fixtures.Plan([[1], [26], [4]])
        )
        harness = self.harness(source("qwen4"), runtime)
        final = {
            "role": "assistant",
            "content": " one, two, three, fo ",
            "reasoning_content": "count",
        }
        body = fixtures.chat_body(
            continue_final_message=True, add_generation_prompt=False
        )
        body["messages"].append(final)
        prompt = self.post(harness, "/apply-template", body)["prompt"]
        self.assertTrue(
            prompt.endswith("<think>count</think> one, two, three, fo "), prompt
        )
        count = self.post(harness, "/v1/chat/completions/count_tokens", body)
        response = self.post(harness, "/v1/chat/completions", body)
        self.assertEqual(count["input_tokens"], response["usage"]["prompt_tokens"])
        self.assertEqual(response["choices"][0]["message"]["content"], "plain answer\n")
        final.update(content=None, reasoning_content="count ")
        body.pop("add_generation_prompt")
        prompt = self.post(harness, "/apply-template", body)["prompt"]
        self.assertTrue(prompt.endswith("<think>count "), prompt)
        status, _, data = harness.request(
            "POST", "/v1/chat/completions", {**body, "stream": True}
        )
        self.assertEqual(status, 200, data)
        self.assertIn(b'"reasoning_content"', data)
        self.assertIn(b"because ", data)
        self.assertIn(b"plain answer", data)

    def test_continuation_respects_the_effective_reasoning_switch(self):
        for options, fields in (
            ({"reasoning_effort": "none"}, {"enable_thinking": True}),
            ({"default_reasoning_effort": "none"}, {}),
            ({}, {"reasoning_effort": "none"}),
            ({}, {"chat_template_kwargs": {"enable_thinking": False}}),
        ):
            app = chat_frontend(source("qwen4"), **options)
            body = fixtures.chat_body(continue_final_message=True, **fields)
            final = {"role": "assistant", "content": "", "reasoning_content": "plan"}
            body["messages"].append(final)
            for operation in (app.prepare, app.apply_template, app.count_tokens):
                with self.assertRaisesRegex(APIError, "cannot resume reasoning"):
                    operation(body, deadline=fixtures.FOREVER)
            final["content"] = "answer"
            self.assertTrue(app.prepare(body, deadline=fixtures.FOREVER).answering)

    def test_continuation_tokenizes_the_open_turn_and_quotes_literal_tags(self):
        app = chat_frontend(source("qwen4_gguf"))
        body = fixtures.chat_body(continue_final_message=True, reasoning_effort="none")
        final = {"role": "assistant", "content": "one, two, three, fo"}
        body["messages"].append(final)
        for prefix in ("one, two, three, fo", " <think> trip <|im_end|> "):
            final["content"] = prefix
            job = app.prepare(body, deadline=fixtures.FOREVER)
            text = app.tokenizer.decode(list(job.prompt_tokens))
            self.assertTrue(text.endswith("<think></think>" + prefix), text)
            self.assertEqual(job.generation_prompt_tokens, 0)
            self.assertFalse(job.thinking)
            for tag, count in (("<think>", 1), ("<|im_end|>", 2)):
                self.assertEqual(
                    list(job.prompt_tokens).count(
                        app.tokenizer.convert_tokens_to_ids(tag)
                    ),
                    count,
                )

    def test_continue_final_message_errors(self):
        harness = self.harness(source("qwen4"))
        body = fixtures.chat_body(continue_final_message=True)
        self.post(harness, "/v1/chat/completions", body, 400)
        body["messages"].append({"role": "assistant", "content": ""})
        self.post(harness, "/v1/chat/completions", body, 400)
        body["messages"][-1]["content"] = "word"
        for invalid in [
            {"add_generation_prompt": True},
            {"add_generation_prompt": 0},
            {"continue_final_message": "true"},
            {"response_format": {"type": "json_object"}},
        ]:
            self.post(harness, "/v1/chat/completions", {**body, **invalid}, 400)

    def test_every_request_path_uses_the_template_chosen_at_startup(self):
        harness = self.harness(
            source("qwen36"), fixtures.FakeRuntime(fixtures.Plan([[1]]))
        )
        chosen = harness.app.chat_templates.select(None)
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(
            json.loads(payload)["chat_template"],
            {"later_system": PATCHED, "later_tools": TOP_LEVEL},
        )
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Later"},
            {"role": "user", "content": "Again"},
        ]
        for path, render in (
            (
                "/apply-template",
                lambda: self.post(harness, "/apply-template", {"messages": messages}),
            ),
            (
                "/v1/chat/completions",
                lambda: self.post(
                    harness,
                    "/v1/chat/completions",
                    {"messages": messages, "max_tokens": 1},
                ),
            ),
            (
                "/v1/messages/count_tokens",
                lambda: self.post(
                    harness, "/v1/messages/count_tokens", {"messages": messages}
                ),
            ),
        ):
            with self.subTest(path=path):
                harness.tokenizer.templates.clear()
                render()
                used = {
                    kwargs["chat_template"] for _, kwargs in harness.tokenizer.templates
                }
                self.assertEqual(used, {chosen.source})
        prompt = self.post(harness, "/apply-template", {"messages": messages})["prompt"]
        self.assertIn(
            "<|im_start|>system\nLater<|im_end|>\n<|im_start|>user\nAgain", prompt
        )
        self.assertEqual(harness.tokenizer.renderer.chat_template, source("qwen36"))

    def test_requests_carry_the_length_of_their_generation_prompt(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Again"},
        ]
        image = {"url": fixtures.png_data_url()}
        with_image = [
            *messages[:-1],
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": image},
                    {"type": "text", "text": "Again"},
                ],
            },
        ]

        def frontend(name, *special):
            return fixtures.make_frontend(
                chat_tokenizer(source(name), *special), vision=True
            )

        for name in ("qwen36_gguf", "qwen38_gguf"):
            app = frontend(name, "<|im_start|>", "<|im_end|>", QWEN.image_pad)
            self.assertTrue(
                app.chat_templates.describe().endswith("generation prompt 5-7 tokens")
            )
            # <|im_start|> assistant \n <think> \n\n </think> \n\n, or the first four.
            for effort, expected in (("none", 7), ("high", 5)):
                with self.subTest(name=name, effort=effort):
                    body = {
                        "model": "test-model",
                        "messages": messages,
                        "reasoning_effort": effort,
                    }
                    job = app.prepare(body, deadline=fixtures.FOREVER)
                    self.assertEqual(job.generation_prompt_tokens, expected)
                    history = app.apply_template(
                        {**body, "add_generation_prompt": False},
                        deadline=fixtures.FOREVER,
                    )
                    self.assertSequenceEqual(
                        job.prompt_tokens[:-expected],
                        app.tokenizer(history, add_special_tokens=False)["input_ids"],
                    )
                    # Images precede it, so expanding them keeps its length.
                    image_job = app.prepare(
                        {**body, "messages": with_image}, deadline=fixtures.FOREVER
                    )
                    self.assertEqual(image_job.generation_prompt_tokens, expected)
                    self.assertEqual(
                        image_job.prompt_tokens[-expected:],
                        job.prompt_tokens[-expected:],
                    )
        # The template says where its generation prompt starts.
        app = frontend("qwen36_gguf", "<|im_end|>")
        body = {"model": "test-model", "messages": messages}
        job = app.prepare(body, deadline=fixtures.FOREVER)
        history = app.apply_template(
            {**body, "add_generation_prompt": False}, deadline=fixtures.FOREVER
        )
        self.assertGreater(job.generation_prompt_tokens, 0)
        self.assertSequenceEqual(
            job.prompt_tokens[: -job.generation_prompt_tokens],
            app.tokenizer(history, add_special_tokens=False)["input_ids"],
        )

    def test_requests_carry_the_end_of_their_head(self):
        """So that the engine keeps a state there for the next conversation."""
        first = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Again"},
        ]
        other = [{"role": "user", "content": "Something else"}]
        system = {"role": "system", "content": "Leading instructions"}
        tool = fixtures.function_tool(
            "read",
            description="Reads a file",
            parameters={"type": "object", "properties": {}},
        )
        for template, chat_format, user, special in (
            ("qwen38_gguf", QWEN, "<|im_start|>user", ("<|im_start|>", "<|im_end|>")),
            (
                "flint",
                FLINT,
                "<|user|>",
                ("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"),
            ),
        ):
            app = fixtures.make_frontend(
                chat_tokenizer(source(template), *special), chat_format=chat_format
            )
            for name, head, tools in (
                ("system", [system], None),
                ("tools", [], [tool]),
                ("both", [system], [tool]),
                ("neither", [], None),
            ):
                with self.subTest(template=template, name=name):
                    bodies = [
                        {
                            "model": "test-model",
                            "messages": head + conversation,
                            **({"tools": tools} if tools else {}),
                        }
                        for conversation in (first, other)
                    ]
                    jobs = [
                        app.prepare(body, deadline=fixtures.FOREVER) for body in bodies
                    ]
                    if not head and not tools:
                        self.assertEqual([job.head_tokens for job in jobs], [0, 0])
                        continue
                    # Up to where the user's turn opens.
                    rendered = app.apply_template(bodies[0], deadline=fixtures.FOREVER)
                    expected = len(
                        app.tokenizer(rendered[: rendered.index(user)])["input_ids"]
                    )
                    self.assertEqual([job.head_tokens for job in jobs], [expected] * 2)
                    self.assertEqual(
                        jobs[0].prompt_tokens[:expected],
                        jobs[1].prompt_tokens[:expected],
                    )
        # A custom template that opens no turn the format's way has no head to find.
        tokenizer = chat_tokenizer(source("qwen38_gguf"), "<|im_start|>", "<|im_end|>")
        app = fixtures.make_frontend(
            tokenizer,
            chat_templates=ChatTemplates(
                tokenizer, override=CustomChatTemplateTests.CUSTOM
            ),
        )
        job = app.prepare(
            {"model": "test-model", "messages": [system, *first]},
            deadline=fixtures.FOREVER,
        )
        self.assertEqual(job.head_tokens, 0)

    def test_an_agent_loop_extends_the_previous_prompt_and_reply_in_every_api(self):
        """So that the cache reads only what the next turn added."""
        parameters = {"type": "object", "properties": {"path": {"type": "string"}}}
        image = fixtures.png_data_url()

        def chat(events):
            messages = [{"role": "system", "content": "You are an agent."}]
            for kind, value in events:
                if kind == "user":
                    messages.append({"role": "user", "content": value})
                elif kind == "image":
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Attached image:"},
                                {"type": "image_url", "image_url": {"url": image}},
                            ],
                        }
                    )
                elif kind == "call":
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": f"Read file {value}.",
                            "tool_calls": [
                                fixtures.tool_call(
                                    "read",
                                    json.dumps({"path": f"{value}.py"}),
                                    f"call_{value}",
                                )
                            ],
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": f"call_{value}",
                            "content": f"line {value}",
                        }
                    )
            tools = [fixtures.function_tool("read", parameters=parameters)]
            return {"messages": messages, "tools": tools}

        def messages_api(events):
            messages = []
            for kind, value in events:
                if kind == "call":
                    messages.append(
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": f"Read file {value}."},
                                {
                                    "type": "tool_use",
                                    "id": f"call_{value}",
                                    "name": "read",
                                    "input": {"path": f"{value}.py"},
                                },
                            ],
                        }
                    )
                    continue
                if kind == "user":
                    block = {"type": "text", "text": value}
                elif kind == "image":
                    block = {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image.split(",", 1)[1],
                        },
                    }
                else:
                    block = {
                        "type": "tool_result",
                        "tool_use_id": f"call_{value}",
                        "content": f"line {value}",
                    }
                if messages and messages[-1]["role"] == "user":
                    messages[-1]["content"].append(block)
                else:
                    messages.append({"role": "user", "content": [block]})
            body = {
                "model": "test-model",
                "system": "You are an agent.",
                "messages": messages,
                "tools": [{"name": "read", "input_schema": parameters}],
                "thinking": {"type": "adaptive"},
            }
            return anthropic_dialect.to_chat_prompt(
                body, thinking_resolver=lambda signature: signature
            )

        def responses_api(events):
            items = []
            for kind, value in events:
                if kind == "user":
                    items.append({"type": "message", "role": "user", "content": value})
                elif kind == "image":
                    items.append(
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "Attached image:"},
                                {"type": "input_image", "image_url": image},
                            ],
                        }
                    )
                elif kind == "call":
                    items += [
                        {
                            "type": "reasoning",
                            "summary": [],
                            "content": [
                                {
                                    "type": "reasoning_text",
                                    "text": f"Read file {value}.",
                                }
                            ],
                        },
                        {
                            "type": "function_call",
                            "call_id": f"call_{value}",
                            "name": "read",
                            "arguments": json.dumps({"path": f"{value}.py"}),
                        },
                    ]
                else:
                    items.append(
                        {
                            "type": "function_call_output",
                            "call_id": f"call_{value}",
                            "output": f"line {value}",
                        }
                    )
            body = {
                "instructions": "You are an agent.",
                "tools": [
                    {"type": "function", "name": "read", "parameters": parameters}
                ],
            }
            return responses_dialect.to_chat_body(body, items)[0]

        # A task, two turns of a call and its result, then the reply that calls again.
        loop = [("user", "Fix the test"), ("call", 0), ("result", 0)]
        loop += [("call", 1), ("result", 1)]
        previous = [*loop, ("call", 2)]
        added = {
            "a tool result": [("result", 2)],
            "a user message": [("result", 2), ("user", "Also the docs")],
            "a user image": [("result", 2), ("image", None)],
        }
        for name in ("qwen38", "qwen38_gguf"):
            app = fixtures.make_frontend(
                chat_tokenizer(
                    source(name), "<|im_start|>", "<|im_end|>", QWEN.image_pad
                ),
                vision=True,
            )

            def tokens(body, *, reply=False):
                job = app.prepare(
                    {**body, "model": "test-model", "reasoning_effort": "medium"},
                    deadline=fixtures.FOREVER,
                )
                # What the cache holds: the prompt without a next generation prompt.
                end = len(job.prompt_tokens) - job.generation_prompt_tokens
                return job.prompt_tokens[:end] if reply else job.prompt_tokens

            # The third reply as the model writes it after the prompt's <think>.
            reply = app.tokenizer(
                "Read file 2.\n</think>\n\n<tool_call>\n<function=read>\n"
                "<parameter=path>\n2.py\n</parameter>\n</function>\n</tool_call>"
                "<|im_end|>",
                add_special_tokens=False,
            )["input_ids"]
            for api, body in (
                ("chat", chat),
                ("messages", messages_api),
                ("responses", responses_api),
            ):
                cached = [*tokens(body(loop)), *reply]
                with self.subTest(name=name, api=api):
                    # The template's line break after <|im_end|>, no model's.
                    rendered = tokens(body(previous), reply=True)
                    self.assertSequenceEqual(rendered[: len(cached)], cached)
                for label, events in added.items():
                    with self.subTest(name=name, api=api, added=label):
                        following = tokens(body(previous + events))
                        self.assertGreater(len(following), len(cached))
                        self.assertSequenceEqual(following[: len(cached)], cached)

    def test_template_kwargs_are_template_variables(self):
        """Its own enable_thinking outranks the effort."""
        messages = [{"role": "user", "content": "Hi"}]
        qwen = source("qwen36_gguf")
        off, on = {"enable_thinking": False}, {"enable_thinking": True}
        for options, extra, kwargs, thinking, tokens in (
            ({}, {}, off, False, 7),
            ({"default_reasoning_effort": "high"}, {}, off, False, 7),
            ({}, {"reasoning_effort": "high"}, off, False, 7),
            ({}, {"reasoning_effort": "none"}, on, True, 5),
            ({}, {}, {"reasoning_effort": ["high"]}, True, 5),
        ):
            with self.subTest(options=options, extra=extra, kwargs=kwargs):
                job = chat_frontend(qwen, **options).prepare(
                    {
                        "model": "test-model",
                        "messages": messages,
                        "chat_template_kwargs": kwargs,
                        **extra,
                    },
                    deadline=fixtures.FOREVER,
                )
                self.assertEqual(
                    (job.thinking, job.generation_prompt_tokens), (thinking, tokens)
                )
        # A switch Splash does not set, as DeepSeek's templates name it.
        switch = (
            "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>"
            "{% if thinking %}<think>{% else %}</think>{% endif %}{% endif %}"
        )
        app = chat_frontend(switch)
        body = {"model": "test-model", "messages": messages}
        with mock.patch.object(
            chat_templates,
            "_generation_prompt",
            wraps=chat_templates._generation_prompt,
        ) as probe:
            for kwargs, expected in ((None, False), ({"thinking": True}, True)) * 2:
                job = app.prepare(
                    {**body, "chat_template_kwargs": kwargs},
                    deadline=fixtures.FOREVER,
                )
                self.assertEqual(job.thinking, expected)
        self.assertEqual(probe.call_count, 1)
        # A top-level enable_thinking is the same switch, sent either way.
        for top, kwargs, extra, thinking in (
            (False, None, {"reasoning_effort": "high"}, False),
            (True, None, {"reasoning_effort": "none"}, True),
            (False, off, {}, False),
        ):
            with self.subTest(top=top, kwargs=kwargs, extra=extra):
                job = chat_frontend(qwen).prepare(
                    {
                        "model": "test-model",
                        "messages": messages,
                        "enable_thinking": top,
                        "chat_template_kwargs": kwargs,
                        **extra,
                    },
                    deadline=fixtures.FOREVER,
                )
                self.assertEqual(job.thinking, thinking)
        for fields, error in (
            ({"enable_thinking": "false"}, "enable_thinking must be a boolean"),
            (
                {"enable_thinking": True, "chat_template_kwargs": off},
                "enable_thinking and chat_template_kwargs enable_thinking differ",
            ),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(APIError, error):
                app.prepare({**body, **fields}, deadline=fixtures.FOREVER)
        for kwargs, error in (
            ("on", "must be an object"),
            ({"tools": []}, "cannot set tools"),
            ({"add_generation_prompt": False}, "cannot set add_generation_prompt"),
            ({"enable_thinking": 0}, "enable_thinking must be a boolean"),
            ({"enable_thinking": "false"}, "enable_thinking must be a boolean"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(APIError, error):
                app.prepare(
                    {**body, "chat_template_kwargs": kwargs}, deadline=fixtures.FOREVER
                )

    def test_probed_generation_prompts_are_kept_within_a_byte_budget(self):
        """One larger than the budget is not kept."""
        with mock.patch.object(chat_templates, "_PROBED_OPTIONS_BYTES", 4096):
            template = ChatTemplates(tokenizer(BY_EFFORT)).select(None)
        options = template_options(
            reasoning_effort=None,
            preserve_thinking=None,
            tools=None,
            add_generation_prompt=True,
        )
        with mock.patch.object(
            chat_templates,
            "_generation_prompt",
            wraps=chat_templates._generation_prompt,
        ) as probe:
            for context, probes in (
                ("a" * 1500, 1),
                ("a" * 1500, 1),
                ("b" * 5000, 2),
                ("b" * 5000, 3),
                ("a" * 1500, 3),
                ("c" * 1500, 4),
                ("d" * 1500, 5),
                ("a" * 1500, 6),
            ):
                text, _ = template.generation_prompt({**options, "context": context})
                self.assertEqual(text, "<|im_start|>assistant\n<think>")
                self.assertEqual(probe.call_count, probes)

    def test_probed_generation_prompts_count_their_text_and_tokens(self):
        """A prompt that alone outgrows the budget is probed every time."""
        prefixed = BY_EFFORT.replace(
            "<|im_start|>assistant\n", "<|im_start|>assistant\n{{ prefix }}", 1
        )
        with mock.patch.object(chat_templates, "_PROBED_OPTIONS_BYTES", 4096):
            template = ChatTemplates(
                chat_tokenizer(prefixed, "<|im_start|>", "<|im_end|>")
            ).select(None)
        options = template_options(
            reasoning_effort=None,
            preserve_thinking=None,
            tools=None,
            add_generation_prompt=True,
        )
        with mock.patch.object(
            chat_templates,
            "_generation_prompt",
            wraps=chat_templates._generation_prompt,
        ) as probe:
            for prefix, probes in (
                ("p" * 10, 1),
                ("p" * 10, 1),
                ("p" * 1000, 2),
                ("p" * 1000, 3),
                ("p" * 10, 3),
            ):
                text, tokens = template.generation_prompt({**options, "prefix": prefix})
                self.assertEqual(text, f"<|im_start|>assistant\n{prefix}<think>")
                self.assertGreater(len(tokens), len(prefix))
                self.assertEqual(probe.call_count, probes)

    def test_both_template_switches_follow_the_thinking_mode(self):
        """A template may read either; "none" is never dropped into thinking."""
        # Checks the effort whether or not thinking is on.
        rejects_none = (
            "{% if reasoning_effort is defined and reasoning_effort != 'low' %}"
            "{{ raise_exception('Unexpected reasoning effort') }}{% endif %}"
            "{% for m in messages %}<|im_start|>{{ m.role }}\n"
            "{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if enable_thinking is false %}<think>\n\n</think>\n\n"
            "{% else %}<think>\n{% endif %}{% endif %}"
        )
        off, on = {"enable_thinking": False}, {"enable_thinking": True}
        unset = {"enable_thinking": None}
        effort_none = {"reasoning_effort": "none"}
        effort_high = {"reasoning_effort": "high"}
        cases = (
            # Template, server default, request fields, thinking.
            (BY_EFFORT, None, {"reasoning_effort": "none"}, False),
            (BY_EFFORT, None, {"reasoning_effort": "low"}, True),
            (BY_EFFORT, "high", {"chat_template_kwargs": off}, False),
            (BY_EFFORT, "none", {"chat_template_kwargs": on}, True),
            (BY_EFFORT, "none", {"chat_template_kwargs": unset}, False),
            (source("qwen36_gguf"), "none", {"chat_template_kwargs": unset}, False),
            (rejects_none, None, {"reasoning_effort": "none"}, False),
            (rejects_none, None, {"reasoning_effort": "low"}, True),
            # Qwen3.8's rejects "none" only while thinking.
            (source("qwen38"), "none", {}, False),
            (source("qwen38"), "none", {"chat_template_kwargs": on}, True),
            (source("qwen38"), None, {"chat_template_kwargs": effort_none}, False),
            (source("qwen4"), None, {"chat_template_kwargs": effort_none}, False),
            # An effort there outranks the request's own, and its switch with it.
            (
                source("qwen4"),
                None,
                {"reasoning_effort": "none", "chat_template_kwargs": effort_high},
                True,
            ),
        )
        body = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}
        for template, default, fields, thinking in cases:
            app = chat_frontend(template, default_reasoning_effort=default)
            with self.subTest(template=template[:40], default=default, fields=fields):
                job = app.prepare({**body, **fields}, deadline=fixtures.FOREVER)
                self.assertEqual(job.thinking, thinking)

    def test_a_template_with_no_way_to_turn_thinking_off_renders_its_least_effort(
        self,
    ):
        """The least effort it takes, by the server's aliases."""

        def template(efforts):
            return (
                "{% if reasoning_effort is defined and reasoning_effort not in "
                + repr(efforts)
                + " %}{{ raise_exception('Unsupported effort') }}{% endif %}"
                "{% for m in messages %}<|im_start|>{{ m.role }}\n"
                "{{ m.content }}<|im_end|>\n{% endfor %}"
                "{% if add_generation_prompt %}<|im_start|>assistant\n"
                "{{ reasoning_effort | default('its own') }}\n{% endif %}"
            )

        body = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}
        off = {"chat_template_kwargs": {"enable_thinking": False}}
        for efforts, least in (
            (["low", "medium", "high", "xhigh"], "low"),
            (["minimal", "high"], "minimal"),
            (["xhigh"], "xhigh"),
            ([], None),
        ):
            app = chat_frontend(template(efforts))
            for fields in ({"reasoning_effort": "none"}, off):
                with self.subTest(efforts=efforts, fields=fields):
                    prompt = app.apply_template(
                        {**body, **fields}, deadline=fixtures.FOREVER
                    )
                    self.assertTrue(
                        prompt.endswith(
                            f"<|im_start|>assistant\n{least or 'its own'}\n"
                        ),
                        prompt,
                    )
            with self.subTest(efforts=efforts):
                self.assertEqual(
                    app.effort_aliases.get("none"), least, app.effort_aliases
                )
                self.assertIs(app.reasoning["thinks"], least is not None)

    def test_only_muse_glimmer_s_template_needs_a_tool_result_s_call_id(self):
        # It names the result's tool in its header.
        needs = [
            path.stem
            for path in sorted(FIXTURES.glob("*.jinja"))
            if ChatTemplates(
                tokenizer(path.read_text()), opens_own_message=path.stem == "inkling2"
            )
            .select(None)
            .needs_tool_call_id
        ]
        self.assertEqual(needs, ["muse_glimmer"])

    def test_only_a_template_that_reads_a_response_format_is_given_one(self):
        # Of the shipped templates Muse Glimmer's alone reads response_format.
        reads = [
            path.name
            for path in sorted(FIXTURES.glob("*.jinja"))
            if chat_templates._template_reads(path.read_text(), "response_format")
        ]
        self.assertEqual(reads, ["muse_glimmer.jinja"])
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
        formats = (
            {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}},
            {"type": "json_object"},
        )
        reading = "{{ messages[0].content }}{{ response_format | tojson }}"
        for source, given in ((None, False), (reading, True)):
            tokenizer = fixtures.FakeTokenizer()
            if source is not None:
                tokenizer.chat_template = source
            frontend = fixtures.make_frontend(tokenizer)
            self.assertEqual(
                frontend.chat_templates.select(None).reads_response_format, given
            )
            for response_format in formats:
                with self.subTest(source=source, response_format=response_format):
                    tokenizer.templates.clear()
                    frontend.prepare(
                        fixtures.chat_body(response_format=response_format),
                        deadline=fixtures.FOREVER,
                    )
                    (_, options) = tokenizer.templates[-1]
                    self.assertEqual(
                        options.get("response_format"),
                        response_format if given else None,
                    )
            # A request for text states no format to tell of.
            tokenizer.templates.clear()
            frontend.prepare(
                fixtures.chat_body(response_format={"type": "text"}),
                deadline=fixtures.FOREVER,
            )
            self.assertNotIn("response_format", tokenizer.templates[-1][1])

    def test_the_shipped_templates_render_each_effort_as_they_did(self):
        """Those that have an off switch."""

        def before(template_tokenizer, messages, options):
            effort = options.get("reasoning_effort")
            retry = dict(options)
            if effort in chat_templates.REASONING_EFFORT_ALIASES:
                retry["reasoning_effort"] = chat_templates.REASONING_EFFORT_ALIASES[
                    effort
                ]
            elif effort == "none" and options.get("enable_thinking") is False:
                del retry["reasoning_effort"]
            else:
                return template_tokenizer.apply_chat_template(messages, **options)
            try:
                return template_tokenizer.apply_chat_template(messages, **options)
            except TemplateError as error:
                try:
                    return template_tokenizer.apply_chat_template(messages, **retry)
                except TemplateError:
                    raise error from None

        def outcome(render):
            try:
                return render()
            except TemplateError as error:
                return type(error), str(error)

        messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ]
        names = sorted(path.stem for path in FIXTURES.glob("*.jinja"))
        self.assertIn("flint", names)
        for name in set(names) - {"muse_glimmer", "nemochonk"}:
            template_tokenizer = tokenizer(source(name))
            cases = [
                template_options(
                    reasoning_effort=effort,
                    preserve_thinking=None,
                    tools=None,
                    add_generation_prompt=True,
                    enable_thinking=enable,
                )
                for effort in (None, *REASONING_EFFORTS)
                for enable in (None, True, False)
            ]
            # An effort a request's chat_template_kwargs set over its switch.
            cases += [
                {"enable_thinking": enable, "reasoning_effort": effort}
                for effort in ("none", "low")
                for enable in (True, False)
            ]
            for case in cases:
                options = {"chat_template": source(name), "tokenize": False, **case}
                with self.subTest(name=name, case=case):
                    self.assertEqual(
                        outcome(
                            lambda: chat_templates.render_chat_template(
                                template_tokenizer, messages, options
                            )[0]
                        ),
                        outcome(lambda: before(template_tokenizer, messages, options)),
                    )

    def test_a_refusal_reaches_the_client_past_the_effort_alias(self):
        # A template that takes high but not its alias, xhigh: its own refusal is said.
        template = (
            "{% if reasoning_effort is defined and reasoning_effort == 'xhigh' %}"
            "{{ raise_exception('Unsupported effort xhigh.') }}{% endif %}"
            "{% for m in messages %}{% if m.content == 'refused' %}"
            "{{ raise_exception('This template refuses it.') }}{% endif %}"
            "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}"
        )
        app = chat_frontend(template)
        body = {
            "model": "test-model",
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "refused"}],
        }
        with self.assertRaises(APIError) as caught:
            app.prepare(body, deadline=fixtures.FOREVER)
        self.assertEqual(
            caught.exception.message,
            "messages could not be rendered: This template refuses it.",
        )

    def test_a_rendered_message_is_freed_without_a_collection(self):
        class Text(str):
            """A text that a weak reference can watch."""

        app = chat_frontend(source("qwen4"))
        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)
        text = Text("look at this")
        kept = weakref.ref(text)
        body = {"model": "test-model", "messages": [{"role": "user", "content": text}]}
        job = app.prepare(body, deadline=fixtures.FOREVER)
        self.assertGreater(len(job.prompt_tokens), 0)
        del text, body
        self.assertIsNone(kept())

    class ScoringTokenizer(fixtures.TemplateTokenizer, fixtures.CharTokenizer):
        """Renders the real template; one token per character for answer slots."""

    def test_scoring_prompts_render_without_thinking_in_the_startup_template(self):
        """One that turns reasoning off by reasoning_effort closes its block."""
        tokenizer = self.ScoringTokenizer(BY_EFFORT)
        app = fixtures.make_frontend(tokenizer, max_context=8192, vision=True)
        tokenizer.templates.clear()
        judgment, _ = scoring.prepare_judgment(
            app,
            fixtures.judgment_body(),
            deadline=fixtures.FOREVER,
            disconnected=fixtures.stays_connected,
        )
        systemone = scoring.prepare_systemone(
            app,
            {"model": "test-model", "state": {}, "questions": {"q": {"type": "noul"}}},
            deadline=fixtures.FOREVER,
            disconnected=fixtures.stays_connected,
        )
        for job in (judgment, systemone[0][2]):
            prompt = tokenizer.decode(job.prompt_tokens)
            self.assertTrue(prompt.endswith("<think>\n\n</think>\n\n"), prompt[-40:])
        self.assertEqual(
            [kwargs.get("chat_template") for _, kwargs in tokenizer.templates],
            [app.chat_templates.select(None).source] * 2,
        )

    def test_later_tools_render_in_place_or_with_the_top_level_tools(self):
        """In place, the turns before them keep their tokens."""
        qwen = ("<|im_start|>", "<|im_end|>")
        flint = ("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>")
        read = fixtures.function_tool("read", parameters={})
        weather = fixtures.function_tool(
            "weather",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}},
        )
        first = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        text = {"role": "system", "content": "Use metric units."}
        ask = {"role": "user", "content": "Weather in Paris?"}
        for name, template, special, chat_format, in_place in (
            *((name, source(name), qwen, QWEN, False) for name in UPSTREAM),
            ("qwen36, system prompt apart", QWEN36_PROMPT_APART, qwen, QWEN, True),
            ("flint", source("flint"), flint, FLINT, True),
            (
                "flint, block writes the system prompt",
                FLINT_PROMPT_IN_BLOCK,
                flint,
                FLINT,
                False,
            ),
        ):
            app = fixtures.make_frontend(
                chat_tokenizer(template, *special), chat_format=chat_format
            )

            def request(messages, tools, **options):
                # Qwen3.6's keeps earlier reasoning only with preserve_thinking.
                return {
                    "messages": messages,
                    "tools": tools,
                    "preserve_thinking": True,
                    **options,
                }

            def render(messages, tools, **options):
                return app.apply_template(
                    request(messages, tools, **options), deadline=fixtures.FOREVER
                )

            body = request([*first, {**text, "tools": [weather]}, ask], [read])
            with self.subTest(name=name):
                prompt = app.apply_template(body, deadline=fixtures.FOREVER)
                job = app.prepare(body, deadline=fixtures.FOREVER)
                self.assertEqual(set(job.tool_policy.schemas), {"read", "weather"})
                if not in_place:
                    self.assertEqual(
                        prompt, render([*first, text, ask], [read, weather])
                    )
                    continue
                history = render(first, [read], add_generation_prompt=False)
                plain = render([*first, text, ask], [read])
                bare = render([ask], None, add_generation_prompt=False)
                headed = render([ask], [weather], add_generation_prompt=False)
                self.assertTrue(plain.startswith(history))
                self.assertTrue(headed.endswith(bare) and len(headed) > len(bare))
                declaration = headed[: -len(bare)]
                self.assertEqual(prompt, history + declaration + plain[len(history) :])
                earlier = app.prepare(request(first, [read]), deadline=fixtures.FOREVER)
                cached = earlier.prompt_tokens[: -earlier.generation_prompt_tokens]
                self.assertEqual(job.prompt_tokens[: len(cached)], cached)

    def test_codex_shaped_responses_render_instructions_first_and_later_in_place(self):
        harness = self.harness(source("qwen36_gguf"), fixtures.FakeRuntime())
        body = {
            "instructions": "Base instructions",
            "input": [
                {"type": "message", "role": "developer", "content": "Permissions"},
                {"type": "message", "role": "developer", "content": "Environment"},
                {"type": "message", "role": "user", "content": "Start"},
                {"type": "message", "role": "developer", "content": "Mode changed"},
                {"type": "message", "role": "user", "content": "Continue"},
            ],
        }
        chat, _ = responses_dialect.to_chat_body(body, body["input"])
        prompt = harness.app._render_prompt(
            harness.app._prepare_prompt(
                chat, None, deadline=fixtures.FOREVER, without_slot=nullcontext
            ),
            float("inf"),
            0,
            check_context=False,
        ).text
        self.assertTrue(
            prompt.startswith(
                "<|im_start|>system\nBase instructions\n\nPermissions\n\nEnvironment"
                "<|im_end|>\n<|im_start|>user\nStart<|im_end|>\n"
                "<|im_start|>system\nMode changed<|im_end|>\n"
                "<|im_start|>user\nContinue<|im_end|>\n"
            ),
            prompt,
        )

    def test_codex_shaped_responses_declare_a_changed_tool_once(self):
        """Codex sends what changed in a later additional_tools item."""
        harness = self.harness(source("qwen4_gguf"), fixtures.FakeRuntime())
        self.assertEqual(harness.app.chat_templates.select(None).later_tools, TOP_LEVEL)

        def declared(*tools):
            namespace = {"type": "namespace", "name": "functions", "tools": [*tools]}
            return {
                "type": "additional_tools",
                "role": "developer",
                "tools": [namespace],
            }

        def tool(name, description):
            return {
                "type": "function",
                "name": name,
                "description": description,
                "parameters": {"type": "object"},
            }

        body = {
            "input": [
                declared(
                    tool("exec_command", "Runs a command."),
                    tool("view_image", "Shows an image."),
                ),
                {"type": "message", "role": "user", "content": "Start"},
                {"type": "message", "role": "developer", "content": "Tools changed."},
                declared(tool("exec_command", "Runs a command in a directory.")),
                {"type": "message", "role": "developer", "content": "view_image left."},
                {"type": "message", "role": "user", "content": "Continue"},
            ],
        }
        chat, names = responses_dialect.to_chat_body(body, body["input"])
        prompt = harness.app._render_prompt(
            harness.app._prepare_prompt(
                chat, names, deadline=fixtures.FOREVER, without_slot=nullcontext
            ),
            float("inf"),
            0,
            check_context=False,
        ).text
        self.assertEqual(prompt.count('"name": "functions__exec_command"'), 1)
        self.assertIn("Runs a command in a directory.", prompt)
        self.assertNotIn("Runs a command.", prompt)
        self.assertIn('"name": "functions__view_image"', prompt)
        self.assertLess(prompt.index("</tools>"), prompt.index("Start"))
        self.assertLess(prompt.index("Start"), prompt.index("Tools changed."))
        self.assertLess(
            prompt.index("Tools changed."), prompt.index("view_image left.")
        )
        self.assertLess(prompt.index("view_image left."), prompt.index("Continue"))

    def test_unsupported_template_rejects_later_system_messages(self):
        text = source("qwen36").replace(
            "{{- raise_exception('System message must be at the beginning.') }}",
            "{{- '' }}",
        )
        runtime = fixtures.FakeRuntime()
        harness = self.harness(text, runtime)
        self.assertEqual(
            harness.app.chat_templates.select(None).later_system, UNSUPPORTED
        )
        later = [
            {"role": "user", "content": "Hi"},
            {"role": "developer", "content": "Later"},
            {"role": "user", "content": "Again"},
        ]
        for path, body in (
            ("/v1/chat/completions", {"messages": later}),
            ("/apply-template", {"messages": later}),
            (
                "/v1/responses",
                {
                    "input": [
                        {"role": message["role"], "content": message["content"]}
                        for message in later
                    ]
                },
            ),
            (
                "/v1/messages/count_tokens",
                {"messages": [later[0], {"role": "system", "content": "x"}, later[2]]},
            ),
        ):
            with self.subTest(path=path):
                harness.tokenizer.templates.clear()
                error = self.post(harness, path, body, 400)["error"]
                self.assertEqual(error["message"], LATER_SYSTEM_UNSUPPORTED)
                self.assertEqual(harness.tokenizer.templates, [])
        self.assertEqual(runtime.requests, [])
        # A leading system message is not a later one.
        prompt = self.post(
            harness,
            "/apply-template",
            {"messages": [{"role": "system", "content": "First"}, later[0]]},
        )["prompt"]
        self.assertTrue(prompt.startswith("<|im_start|>system\nFirst<|im_end|>"))
        # Nor is a later one's declaration of tools, which are offered; its text is.
        tool = fixtures.function_tool("weather")
        declared = {"role": "developer", "tools": [tool]}
        self.assertEqual(
            self.post(
                harness, "/apply-template", {"messages": [later[0], declared, later[2]]}
            ),
            self.post(
                harness,
                "/apply-template",
                {"messages": [later[0], later[2]], "tools": [tool]},
            ),
        )
        error = self.post(
            harness,
            "/apply-template",
            {"messages": [later[0], {**later[1], "tools": [tool]}, later[2]]},
            400,
        )["error"]
        self.assertEqual(error["message"], LATER_SYSTEM_UNSUPPORTED)


class CustomChatTemplateTests(unittest.TestCase):
    """A custom template (--chat-template-file) in place of the tokenizer's."""

    # Renders each message in order: later system messages in place.
    CUSTOM = (
        "{%- for message in messages %}"
        "{{- '[' + message.role + '] ' + message.content + '\\n' }}"
        "{%- endfor %}{%- if add_generation_prompt %}[assistant] {%- endif %}"
    )
    NATIVE = (
        "{%- for message in messages %}{{- message.role + ': ' + message.content"
        " + '\\n' }}{%- endfor %}"
    )

    def test_a_custom_template_that_serves_no_request_stops_startup(self):
        # Splash never falls back from a custom template to the tokenizer's.
        prompts = "a question, of a follow-up and of a tool result"
        for override, refusal in (
            (
                "{{ raise_exception('not this model') }}",
                "serves no request: it cannot render a question: not this model",
            ),
            (
                "{{ messages[0].content.missing() }}",
                "it cannot render a question: 'str object' has no attribute",
            ),
            (
                "{% for message in messages %}",
                "serves no request: line 1: Unexpected end of template",
            ),
            (
                "\n{{ messages | no_such_filter }}",
                "serves no request: line 2: No filter named 'no_such_filter'",
            ),
            # It renders a question, and refuses a later conversation of the probe.
            (
                "{% for message in messages %}{% if message.role == 'tool' %}"
                "{{ raise_exception('Only user and assistant roles!') }}{% endif %}"
                "{% endfor %}" + self.CUSTOM,
                "serves no request: it cannot render a tool result: "
                "Only user and assistant roles!",
            ),
            (
                "{% if messages[0].role == 'system' %}"
                "{{ raise_exception('No system prompt.') }}{% endif %}" + self.CUSTOM,
                "serves no request: it cannot render a follow-up: No system prompt.",
            ),
            # It renders, but opens no assistant turn.
            (self.NATIVE, f"it must end the prompt of {prompts} with the same"),
            (" \n", f"it must end the prompt of {prompts} with the same"),
            # It opens one for a question alone.
            (
                self.CUSTOM.replace(
                    "if add_generation_prompt", "if messages | length == 1"
                ),
                f"it must end the prompt of {prompts} with the same",
            ),
        ):
            with (
                self.subTest(override=override),
                self.assertRaisesRegex(ChatTemplateError, refusal),
            ):
                ChatTemplates(tokenizer(self.NATIVE), override=override)

    def test_a_template_file_is_read_as_written(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Its bytes as written, as transformers reads a chat_template.jinja.
            data = b"\xef\xbb\xbf  " + self.CUSTOM.encode() + b"\r\n\r\n"
            path = root / "custom template.jinja"
            path.write_bytes(data)
            self.assertEqual(read_template_file(path), data.decode())
            (root / "folder").mkdir()
            for name, data, refusal in (
                ("absent.jinja", None, "absent.jinja: No such file or directory"),
                ("folder", None, "folder: Is a directory"),
                ("latin.jinja", "é".encode("latin-1"), "latin.jinja is not UTF-8"),
                ("blank.jinja", b" \n\t", "blank.jinja is empty"),
            ):
                path = root / name
                if data is not None:
                    path.write_bytes(data)
                with (
                    self.subTest(name),
                    self.assertRaisesRegex(ChatTemplateError, refusal),
                ):
                    read_template_file(path)


class LeadingSystemMergeTests(unittest.TestCase):
    def test_many_leading_system_messages_merge_without_copying_again(self):
        """Preparation checks the request's deadline only after them."""
        text = "x" * 1000
        started = time.monotonic()
        merged = chat_messages.normalize_messages(
            [{"role": "system", "content": text}] * 20_000
            + [{"role": "user", "content": "Ask"}],
            vision=True,
        )
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertEqual(merged[0]["content"], "\n\n".join([text] * 20_000))

    def test_a_system_message_s_tools_are_a_declaration_ahead_of_its_text(self):
        """None is left of a message that only declares tools."""

        def tool(name):
            return fixtures.function_tool(name)

        self.assertEqual(
            chat_messages.normalize_messages(
                [
                    {"role": "system", "content": " One", "tools": [tool("a")]},
                    {"role": "developer", "tools": [tool("b")]},
                    {"role": "system", "content": "Two", "tools": []},
                    {"role": "user", "content": "Ask"},
                    {"role": "developer", "content": "Later", "tools": [tool("c")]},
                    {"role": "system", "content": None, "tools": [tool("d")]},
                    {"role": "system", "content": "", "tools": None},
                ],
                vision=True,
            ),
            [
                {"role": "system", "tools": [tool("a")]},
                {"role": "system", "content": " One\n\nTwo"},
                {"role": "system", "tools": [tool("b")]},
                {"role": "user", "content": "Ask"},
                {"role": "system", "tools": [tool("c")]},
                {"role": "system", "content": "Later"},
                {"role": "system", "tools": [tool("d")]},
                {"role": "system", "content": ""},
            ],
        )


def text_parts(*texts, kind="text"):
    return [{"type": kind, "text": text} for text in texts]


class TextPartTests(unittest.TestCase):
    def test_every_api_keeps_text_parts_apart_for_a_template_that_frames_them(self):
        """And joins them for any other: the same conversation in each API."""
        call = fixtures.tool_call("read", {}, "c")
        chat = [
            {"role": "system", "content": text_parts("A", "B")},
            {"role": "developer", "content": "C"},
            {"role": "user", "content": text_parts("D", "E")},
            {
                "role": "assistant",
                "content": text_parts("F", "G"),
                "reasoning_content": text_parts("R", "S"),
                "tool_calls": [call],
            },
            {"role": "tool", "tool_call_id": "c", "content": text_parts("H", "I")},
        ]
        anthropic = anthropic_dialect.to_chat_prompt(
            {
                "model": "m",
                "system": text_parts("A", "B"),
                "messages": [
                    {"role": "system", "content": "C"},
                    {"role": "user", "content": text_parts("D", "E")},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "R"},
                            {"type": "thinking", "thinking": "S"},
                            *text_parts("F", "G"),
                            {
                                "type": "tool_use",
                                "id": "c",
                                "name": "read",
                                "input": {},
                            },
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "c",
                                "content": text_parts("H", "I"),
                            }
                        ],
                    },
                ],
            },
            thinking_resolver=fixtures.no_signed_thinking,
        )["messages"]
        responses = responses_dialect.to_chat_body(
            {},
            [
                {
                    "role": "developer",
                    "content": text_parts("A", "B", kind="input_text"),
                },
                {"role": "developer", "content": "C"},
                {"role": "user", "content": text_parts("D", "E", kind="input_text")},
                {
                    "type": "reasoning",
                    "content": text_parts("R", "S", kind="reasoning_text"),
                },
                {"role": "assistant", "content": text_parts("F", kind="output_text")},
                {"role": "assistant", "content": text_parts("G", kind="output_text")},
                {
                    "type": "function_call",
                    "call_id": "c",
                    "name": "read",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": text_parts("H", "I", kind="input_text"),
                },
            ],
        )[0]["messages"]
        for frames, (system, user, answer, result) in (
            (
                True,
                (
                    text_parts("A", "B\n\nC"),
                    text_parts("D", "E"),
                    text_parts("F", "G"),
                    text_parts("H", "I"),
                ),
            ),
            (False, ("AB\n\nC", "DE", "FG", "HI")),
        ):
            for api, messages in (
                ("chat", chat),
                ("messages", anthropic),
                ("responses", responses),
            ):
                with self.subTest(frames=frames, api=api):
                    self.assertEqual(
                        chat_messages.normalize_messages(
                            messages, vision=True, frames_text_parts=frames
                        ),
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                            {
                                "role": "assistant",
                                "content": answer,
                                "reasoning_content": "RS",
                                "tool_calls": [call],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": "c",
                                "name": "read",
                                "content": result,
                            },
                        ],
                    )


if __name__ == "__main__":
    unittest.main()
