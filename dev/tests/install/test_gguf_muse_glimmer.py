"""Muse Glimmer's GGUFs (general.architecture muse-glimmer): the
configuration and tokenizer the installer derives from a header like
meta-models/Muse-Glimmer-1.5-30B-GGUF's Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
(revision 916bf4e). Its architecture metadata and its tensor table are
fixtures (dev/tests/fixtures/model-configs/muse-glimmer-1.5-30b), and so are
the config.json of the release it was made from,
meta-models/Muse-Glimmer-1.5-30B, its DFlash2 draft's, the configuration the
installer derives from the header (gguf-config.json) and the release's chat
template."""

import datetime
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tokenizers import Tokenizer, pre_tokenizers
from transformers import AutoTokenizer
from transformers.utils import chat_template_utils

from dev.tests.installer_fixtures import (
    CONFIGS,
    CONTROL,
    NORMAL,
    USER_DEFINED,
    write_target,
)
from install import gguf, models

FIXTURES = CONFIGS / "muse-glimmer-1.5-30b"
TEMPLATE = (CONFIGS.parent / "chat_templates/muse_glimmer.jinja").read_text()
LAYERS = 52
# Muse Glimmer's added tokens, IDs 200000 to 202047, every one a control
# token: those its release names, and the reserved ones.
BASE = 200000
NAMED = {
    200000: "<|begin_of_text|>",
    200001: "<|end_of_text|>",
    200007: "<|eom|>",
    200008: "<|eot|>",
    200018: "<|finetune_right_pad|>",
    200022: "<|start|>",
    200023: "<|message|>",
    200080: "<|image_start|>",
    200081: "<|image_end|>",
    200082: "<|vid_start|>",
    200083: "<|vid_end|>",
    200087: "<|vid_frame_separator|>",
    200090: "<|image|>",
    200091: "<|video|>",
    200092: "<|patch|>",
}
ADDED = [
    NAMED.get(index, f"<|reserved_special_token_{index - BASE}|>")
    for index in range(BASE, 202048)
]
BOS, EOS, EOM, EOT, START, MESSAGE = 200000, 200001, 200007, 200008, 200022, 200023
# The day the template reads (strftime_now) where a test renders it.
TODAY = datetime.datetime(2027, 1, 2)


def header_values():
    """The header's metadata: the fixture's architecture metadata and a
    tokenizer of Muse Glimmer's 202048 tokens, its added tokens at their IDs,
    which begins a text with its BOS. The vocabulary holds "abc" whole, which
    no merge makes."""
    tokens = sorted(pre_tokenizers.ByteLevel.alphabet()) + ["ab", "abc"]
    tokens += [f"[base{index}]" for index in range(BASE - len(tokens))]
    return json.loads((FIXTURES / "gguf-metadata.json").read_text()) | {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "inkling2",
        "tokenizer.ggml.tokens": tokens + ADDED,
        "tokenizer.ggml.token_type": [NORMAL] * BASE + [CONTROL] * len(ADDED),
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.bos_token_id": BOS,
        "tokenizer.ggml.eos_token_id": EOS,
        "tokenizer.ggml.padding_token_id": 200018,
        "tokenizer.ggml.eot_token_id": EOT,
        "tokenizer.ggml.add_bos_token": True,
        "tokenizer.ggml.add_sep_token": False,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.chat_template": TEMPLATE,
    }


def changed(key, value):
    """The header's metadata with key at value, or without it for None."""
    values = header_values()
    if value is None:
        del values[key]
    else:
        values[key] = value
    return values


def float32(value):
    """value as a float32 holds it, as the header stores a float."""
    if not isinstance(value, float):
        return value
    return struct.unpack("<f", struct.pack("<f", value))[0]


class MuseGlimmerGgufTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The tokenizer the header derives, which no test changes.
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        header = write_target(root / "muse-glimmer.gguf", header_values(), ())
        cls.files = gguf.tokenizer_files(gguf.Metadata(header))
        for name, data in cls.files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        cls.tokenizer = AutoTokenizer.from_pretrained(
            root / "tokenizer", local_files_only=True
        )

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def metadata(self, values=None):
        path = write_target(
            self.root / "muse-glimmer.gguf",
            header_values() if values is None else values,
            (),
        )
        return gguf.Metadata(path)

    def test_the_derived_config_is_muse_glimmer_s_own(self):
        # The release's shape, its text model under text_config, with the
        # keys and values of that text_config the header states, each as the
        # float32 the header holds where it is a float. Its eos_token_id is
        # the tokens that end a turn, as the release's generation_config.json
        # and its draft's config.json state them; the release's text_config
        # names the first alone.
        config = gguf.model_config(self.metadata())
        release = json.loads((FIXTURES / "config.json").read_text())
        draft = json.loads((FIXTURES / "draft/config.json").read_text())
        self.assertEqual(set(config), {"model_type", "text_config"})
        self.assertEqual(config["model_type"], release["model_type"])
        text, stated = config["text_config"], release["text_config"]
        self.assertEqual(
            {key: float32(value) for key, value in text.items()},
            {
                key: draft[key] if key == "eos_token_id" else float32(stated[key])
                for key in text
            },
        )
        self.assertEqual(text["eos_token_id"][0], stated["eos_token_id"])
        # What the configuration leaves out: the RoPE base and the layers it
        # rotates, which the header states no pattern of (the engine's GGUF
        # plan holds the header's bases to the layout); the post norms'
        # epsilon and the scale of the queries, which are its architecture's
        # and its tensors'; the BOS and the padding token, which are its
        # tokenizer's; and what its tensors show or lack.
        self.assertEqual(
            set(stated) - set(text),
            {
                "rope_parameters",
                "layer_rope_theta",
                "post_norm_eps",
                "qk_scale_factor",
                "bos_token_id",
                "pad_token_id",
                "hidden_activation",
                "attention_bias",
                "attention_dropout",
                "tie_word_embeddings",
                "initializer_range",
                "use_cache",
            },
        )
        # A float is the shortest decimal of the header's float32: the
        # release's 1e-05, and the eight digits of its output_multiplier,
        # 0.19611613513818404, that are the same float32.
        self.assertEqual(
            (text["rms_norm_eps"], text["output_multiplier"]), (1e-05, 0.19611613)
        )
        # The fixture gguf-config.json is this configuration as the
        # installer writes it.
        self.assertEqual(
            models.json_bytes(config), (FIXTURES / "gguf-config.json").read_bytes()
        )

    def test_each_derived_value_is_the_header_s(self):
        values = header_values()
        sliding = [layer % 2 == 0 for layer in range(LAYERS)]
        values |= {
            "muse-glimmer.feed_forward_length": 16384,
            "muse-glimmer.attention.layer_norm_rms_epsilon": 1e-06,
            "muse-glimmer.attention.sliding_window": 4096,
            "muse-glimmer.attention.sliding_window_pattern": sliding,
            "muse-glimmer.logit_scale": 0.25,
            "muse-glimmer.final_logit_softcapping": 30.0,
            "tokenizer.ggml.eos_token_id": EOM,
            "tokenizer.ggml.eot_token_id": EOS,
        }
        text = gguf.model_config(self.metadata(values))["text_config"]
        self.assertEqual(
            text["layer_types"],
            ["sliding_attention" if slides else "full_attention" for slides in sliding],
        )
        self.assertEqual(
            {
                key: text[key]
                for key in (
                    "intermediate_size",
                    "rms_norm_eps",
                    "sliding_window",
                    "output_multiplier",
                    "final_logit_softcapping",
                    "eos_token_id",
                )
            },
            {
                "intermediate_size": 16384,
                "rms_norm_eps": 1e-06,
                "sliding_window": 4096,
                "output_multiplier": 0.25,
                "final_logit_softcapping": 30.0,
                "eos_token_id": [EOM, EOS],
            },
        )

    def test_the_tokens_ending_a_turn_are_stated_or_the_eos_and_the_eot(self):
        # The published header states no tokenizer.ggml.eog_token_ids: its
        # EOS and its EOT end a turn. A header that states the list is taken
        # at it, as Flint's is.
        text = gguf.model_config(self.metadata())["text_config"]
        self.assertEqual(text["eos_token_id"], [EOS, EOT])
        stated = header_values() | {"tokenizer.ggml.eog_token_ids": [EOT, EOM]}
        text = gguf.model_config(self.metadata(stated))["text_config"]
        self.assertEqual(text["eos_token_id"], [EOT, EOM])

    def test_metadata_the_config_cannot_state_is_refused(self):
        for key, value, reason in (
            (
                "muse-glimmer.attention.sliding_window_pattern",
                [True] * (LAYERS - 1),
                "muse-glimmer.attention.sliding_window_pattern",
            ),
            (
                "muse-glimmer.attention.sliding_window_pattern",
                [1] * LAYERS,
                "muse-glimmer.attention.sliding_window_pattern",
            ),
            (
                "muse-glimmer.attention.sliding_window_pattern",
                None,
                "muse-glimmer.attention.sliding_window_pattern",
            ),
            (
                "muse-glimmer.attention.sliding_window",
                None,
                "muse-glimmer.attention.sliding_window",
            ),
            ("muse-glimmer.feed_forward_length", 0, "muse-glimmer.feed_forward_length"),
            ("muse-glimmer.logit_scale", None, "muse-glimmer.logit_scale"),
            (
                "muse-glimmer.final_logit_softcapping",
                20,
                "muse-glimmer.final_logit_softcapping",
            ),
            (
                "muse-glimmer.attention.layer_norm_rms_epsilon",
                None,
                "muse-glimmer.attention.layer_norm_rms_epsilon",
            ),
            ("tokenizer.ggml.eog_token_ids", [], "tokenizer.ggml.eog_token_ids"),
            (
                "tokenizer.ggml.eog_token_ids",
                [200001.0],
                "tokenizer.ggml.eog_token_ids",
            ),
            # A token that ends a turn is a control token of the vocabulary:
            # not a normal one, not one past it.
            (
                "tokenizer.ggml.eos_token_id",
                BASE - 1,
                "special token: tokenizer.ggml.eos_token_id",
            ),
            (
                "tokenizer.ggml.eot_token_id",
                BASE + len(ADDED),
                "special token: tokenizer.ggml.eot_token_id",
            ),
            ("tokenizer.ggml.eot_token_id", None, "tokenizer.ggml.eot_token_id"),
        ):
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(models.ModelError, reason):
                    gguf.model_config(self.metadata(changed(key, value)))
        # Nor a user-defined one, which is text.
        types = header_values()["tokenizer.ggml.token_type"]
        types[EOT] = USER_DEFINED
        with self.assertRaisesRegex(
            models.ModelError, "special token: tokenizer.ggml.eot_token_id"
        ):
            gguf.model_config(
                self.metadata(changed("tokenizer.ggml.token_type", types))
            )

    def test_the_derived_tokenizer_is_muse_glimmer_s(self):
        tokenizer = self.tokenizer
        backend = json.loads(self.files["tokenizer/tokenizer.json"])
        # The inkling2 profile, which the header names: o200k's split, then
        # byte-level BPE, and no normalizer; a piece the vocabulary holds
        # whole is its token before any merge.
        self.assertIsNone(backend["normalizer"])
        self.assertEqual(
            [part["type"] for part in backend["pre_tokenizer"]["pretokenizers"]],
            ["Split", "ByteLevel"],
        )
        self.assertIs(backend["model"]["ignore_merges"], True)
        # Digits in runs of three, a word with its contraction, and Han and
        # katakana with the letters after them, which Flint's splits part.
        pieces = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
        for text, spans in (
            ("12345", [(0, 3), (3, 5)]),
            ("don't", [(0, 5)]),
            ("日本語テキストabc", [(0, 10)]),
        ):
            self.assertEqual([span for _, span in pieces(text)], spans)
        # "abc" is its whole token, though the merges make only "ab".
        self.assertEqual(tokenizer.encode("abc", add_special_tokens=False), [257])
        self.assertEqual(tokenizer.encode("ab", add_special_tokens=False), [256])
        # No NFC: a combining accent stays apart.
        self.assertNotEqual(
            tokenizer.encode("e\u0301", add_special_tokens=False),
            tokenizer.encode("\u00e9", add_special_tokens=False),
        )
        # Every added token is a special token at its ID.
        added = list(range(BASE, BASE + len(ADDED)))
        self.assertEqual(
            tokenizer.encode("".join(ADDED), add_special_tokens=False), added
        )
        self.assertEqual(tokenizer.decode(added, skip_special_tokens=True), "")
        self.assertEqual(
            (tokenizer.bos_token, tokenizer.eos_token, tokenizer.pad_token),
            ("<|begin_of_text|>", "<|end_of_text|>", "<|finetune_right_pad|>"),
        )
        config = json.loads(self.files["tokenizer/tokenizer_config.json"])
        self.assertEqual(config["model_max_length"], 1048576)
        self.assertEqual(self.files["tokenizer/chat_template.jinja"].decode(), TEMPLATE)

    def test_a_header_labelled_llama4_derives_o200k_s_split_by_merges(self):
        # The label the GGUF converter writes for an o200k tokenizer, which
        # ggml-org's, bartowski's and other publishers' GGUFs of Muse Glimmer
        # carry: the inkling2 profile's split and no normalizer, each piece by
        # its merges alone. The two tokenize alike but for a piece the
        # vocabulary holds whole and no merge makes ("abc" here), and Muse
        # Glimmer's vocabulary holds none.
        files = gguf.tokenizer_files(
            self.metadata(changed("tokenizer.ggml.pre", "llama4"))
        )
        backend = json.loads(files["tokenizer/tokenizer.json"])
        inkling2 = json.loads(self.files["tokenizer/tokenizer.json"])
        self.assertIs(backend["model"]["ignore_merges"], False)
        self.assertEqual(backend["pre_tokenizer"], inkling2["pre_tokenizer"])
        self.assertIsNone(backend["normalizer"])
        tokenizer = Tokenizer.from_str(files["tokenizer/tokenizer.json"].decode())
        text = "don't 12345 日本語テキスト ab"
        self.assertEqual(
            tokenizer.encode(text, add_special_tokens=False).ids,
            self.tokenizer.encode(text, add_special_tokens=False),
        )
        self.assertEqual(
            tokenizer.encode("abc", add_special_tokens=False).ids,
            [256, tokenizer.token_to_id("c")],
        )

    def test_a_text_begins_with_the_bos_where_it_takes_special_tokens(self):
        # tokenizer.ggml.add_bos_token: a text encoded with the tokenizer's
        # special tokens, as the server encodes a raw completion's prompt,
        # begins with the BOS; one encoded without them, as it encodes a
        # rendered chat prompt, holds only the BOS it spells.
        tokenizer = self.tokenizer
        for text, special, tokens in (
            ("ab", True, [BOS, 256]),
            ("ab", False, [256]),
            ("<|begin_of_text|>ab", False, [BOS, 256]),
        ):
            with self.subTest(text=text, special=special):
                self.assertEqual(
                    tokenizer(text, add_special_tokens=special)["input_ids"], tokens
                )
        self.assertEqual(tokenizer.encode("ab"), [BOS, 256])

    def test_inserting_the_bos_changes_the_post_processor_alone(self):
        # A header that states no tokenizer.ggml.add_bos_token, or false,
        # derives one tokenizer, of the post-processor every other family's
        # has. This header's differs from it in the post-processor alone,
        # which sets the BOS before a text. tokenizer_config.json states
        # nothing of it: transformers reads no add_bos_token there beside a
        # tokenizer.json.
        key = "tokenizer.ggml.add_bos_token"
        without = gguf.tokenizer_files(self.metadata(changed(key, None)))
        unset = gguf.tokenizer_files(self.metadata(changed(key, False)))
        for name, data in without.items():
            self.assertEqual(data, unset[name], name)
            if name != "tokenizer/tokenizer.json":
                self.assertEqual(data, self.files[name], name)
        inserting = json.loads(self.files["tokenizer/tokenizer.json"])
        plain = json.loads(without["tokenizer/tokenizer.json"])
        self.assertEqual(
            plain.pop("post_processor"),
            {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": False,
                "use_regex": False,
            },
        )
        self.assertEqual(
            inserting.pop("post_processor"),
            {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "bos", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                ],
                "pair": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 1}},
                ],
                "special_tokens": {
                    "bos": {"id": "bos", "ids": [BOS], "tokens": ["<|begin_of_text|>"]}
                },
            },
        )
        # The rest of the two is one tokenizer: megabytes, compared whole.
        self.assertTrue(inserting == plain)

    def test_the_bos_is_inserted_whatever_its_text(self):
        # A post-processor's template reads a token's text up to a space or
        # a colon, and one that begins with `$` as a text to encode. The
        # derived one names the BOS `bos`, so a BOS of such a text begins a
        # text as any other does.
        values = header_values()
        values["tokenizer.ggml.tokens"][BOS] = "$A: bos"
        files = gguf.tokenizer_files(self.metadata(values))
        backend = Tokenizer.from_str(files["tokenizer/tokenizer.json"].decode())
        self.assertEqual(backend.encode("ab").ids, [BOS, 256])
        self.assertEqual(backend.encode("ab").tokens[0], "$A: bos")
        self.assertEqual(backend.encode("ab", add_special_tokens=False).ids, [256])

    def test_insertion_the_tokenizer_cannot_make_is_refused(self):
        # An EOS after a text; a BOS the header does not state, or states as
        # no control token; and a flag that is no boolean.
        for key, value, reason in (
            (
                "tokenizer.ggml.add_eos_token",
                True,
                "EOS insertion is unsupported: tokenizer.ggml.add_eos_token",
            ),
            (
                "tokenizer.ggml.bos_token_id",
                None,
                "missing or invalid GGUF metadata: tokenizer.ggml.bos_token_id",
            ),
            (
                "tokenizer.ggml.bos_token_id",
                BASE - 1,
                "invalid GGUF special token: tokenizer.ggml.bos_token_id",
            ),
            (
                "tokenizer.ggml.add_bos_token",
                1,
                "invalid GGUF metadata: tokenizer.ggml.add_bos_token",
            ),
        ):
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(models.ModelError, reason):
                    gguf.tokenizer_files(self.metadata(changed(key, value)))

    def test_muse_glimmer_s_template_writes_the_bos_its_header_inserts(self):
        # The server encodes a rendered chat prompt without the tokenizer's
        # special tokens, so a chat begins with the BOS only where its
        # template writes it. Muse Glimmer's names bos_token and writes it
        # first: its header, which inserts the BOS, derives its tokenizer.
        self.assertIn("bos_token", TEMPLATE)
        self.assertEqual(self.files["tokenizer/chat_template.jinja"].decode(), TEMPLATE)
        prompt = self.render([{"role": "user", "content": "ab"}])
        self.assertTrue(prompt.startswith("<|begin_of_text|><|start|>"))

    def test_a_template_that_does_not_name_bos_token_is_refused(self):
        # A header that inserts its BOS with a template that writes none
        # would serve chats without one: a template that does not name
        # bos_token is refused, one that holds the BOS's text too, which a
        # template may hold without writing it. A header that inserts no BOS
        # takes any template.
        key = "tokenizer.chat_template"
        turns = "{% for m in messages %}{{ m.content }}<|eot|>{% endfor %}"
        for template in (turns, "<|begin_of_text|>" + turns):
            with self.subTest(template=template):
                with self.assertRaisesRegex(
                    models.ModelError, "its chat template does not name bos_token"
                ):
                    gguf.tokenizer_files(self.metadata(changed(key, template)))
        values = changed(key, turns) | {"tokenizer.ggml.add_bos_token": False}
        files = gguf.tokenizer_files(self.metadata(values))
        self.assertEqual(files["tokenizer/chat_template.jinja"].decode(), turns)

    def render(self, messages, **options):
        """The prompt the header's template renders from messages through
        the derived tokenizer, on TODAY."""
        with mock.patch.object(chat_template_utils, "datetime") as clock:
            clock.now.return_value = TODAY
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **options
            )

    def prompt_tokens(self, text):
        """A rendered prompt's tokens as the server encodes one: without the
        tokenizer's special tokens."""
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def test_the_template_renders_through_the_derived_tokenizer(self):
        text = self.render(
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "ab"},
            ]
        )
        # After the BOS the template writes, its system message, which
        # states the day before the request's instructions; then the user's
        # turn and the opening of the one to generate.
        self.assertTrue(text.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertIn("\n\nCurrent date: 2027-01-02.\n\nBe brief.\n\n", text)
        self.assertTrue(
            text.endswith("<|eot|><|start|>user<|message|>ab<|eot|><|start|>assistant")
        )
        # The prompt holds one BOS, its first token; encoded as a text with
        # its special tokens it would begin with a second.
        tokens = self.prompt_tokens(text)
        self.assertEqual(tokens[0], BOS)
        self.assertEqual(
            [token for token in tokens if token >= BASE],
            [BOS, START, MESSAGE, EOT, START, MESSAGE, EOT, START],
        )
        self.assertEqual(
            self.tokenizer(text, add_special_tokens=True)["input_ids"], [BOS] + tokens
        )
        turn = [START, *self.prompt_tokens("user"), MESSAGE, 256, EOT]
        opening = [START, *self.prompt_tokens("assistant")]
        self.assertEqual(tokens[-len(turn + opening) :], turn + opening)

    def test_the_template_states_the_reasoning_effort(self):
        messages = [{"role": "user", "content": "ab"}]
        for effort, strength in ((None, 512), ("low", 8), ("xhigh", 512)):
            with self.subTest(effort=effort):
                options = {} if effort is None else {"reasoning_effort": effort}
                text = self.render(messages, **options)
                self.assertIn(f"\n\nReasoning strength: {strength}.\n\n", text)
                self.assertTrue(text.endswith("<|start|>assistant"))
                tokens = self.prompt_tokens(text)
                self.assertEqual((tokens[0], tokens.count(BOS)), (BOS, 1))

    def test_the_template_renders_tools_their_calls_and_results(self):
        tool = {
            "name": "get_weather",
            "description": "The weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
        }
        text = self.render(
            [
                {"role": "user", "content": "ab"},
                {"role": "assistant", "reasoning_content": "abc", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
            ],
            tools=[{"type": "function", "function": tool}],
        )
        # The system message declares the tool and names it a recipient.
        self.assertIn(
            '\n{"name": "get_weather", "description": "The weather in a city.", ',
            text,
        )
        self.assertIn(
            '# Valid recipients: "self", "commentary", '
            '"[func_name] (e.g., get_weather)", "user".<|eot|>',
            text,
        )
        # The turn's reasoning, a message to itself, its call, a message to
        # the tool, the tool's result, and the opening of the turn to
        # generate.
        self.assertTrue(
            text.endswith(
                "<|start|>user<|message|>ab<|eot|>"
                "<|start|>assistant to=self<|message|>abc<|eom|>"
                "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
                '<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Paris</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls><|eot|>"
                '<|start|>tool get_weather<|message|><tool_output name="get_weather">\n'
                "Sunny\n</tool_output><|eot|><|start|>assistant"
            )
        )
        # One BOS, first; the reasoning ends its message, every other
        # message its turn.
        tokens = self.prompt_tokens(text)
        self.assertEqual((tokens[0], tokens.count(BOS)), (BOS, 1))
        self.assertEqual(
            [token for token in tokens if token in (EOM, EOT)],
            [EOT, EOT, EOM, EOT, EOT],
        )

    def test_the_fixtures_are_the_real_header_s(self):
        # The fixture tensor table is the real file's 731 tensors, and its
        # metadata the header's architecture keys.
        tensors = json.loads((FIXTURES / "gguf-tensors.json").read_text())
        self.assertEqual(len(tensors), 731)
        metadata = json.loads((FIXTURES / "gguf-metadata.json").read_text())
        self.assertEqual(metadata["general.architecture"], "muse-glimmer")
        self.assertTrue(
            all(
                key.startswith("muse-glimmer.")
                for key in metadata
                if key != "general.architecture"
            )
        )


if __name__ == "__main__":
    unittest.main()
