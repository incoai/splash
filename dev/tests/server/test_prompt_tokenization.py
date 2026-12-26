import json
import random
import unicodedata
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from dev.tests.server_fixtures import NATIVE_CONTEXT, HarnessTestCase
from install.gguf import FLINT_PATTERNS, INKLING2_PATTERN, QWEN35_PATTERN
from server import serve_options
from server.chat_format import QWEN
from server.dialects import scoring
from server.frontend import Frontend
from server.tokenization import PromptTokenizer, tokenizable, unquoted

QWEN38_TEMPLATE = (
    Path(__file__).resolve().parents[1] / "fixtures/chat_templates/qwen38.jinja"
)


def tokenizer():
    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    backend.train_from_iterator(
        ["Hello world!\n", "Release notes 中文 e\u0301 👨‍👩‍👧‍👦\n"],
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    backend.add_special_tokens(
        [
            AddedToken(text, normalized=False, lstrip=False, rstrip=False)
            for text in ("<|im_start|>", "<|im_end|>")
        ]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend)


class PromptTokenizationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = tokenizer()
        self.cache = PromptTokenizer(
            self.tokenizer,
            QWEN.message_boundary,
            NATIVE_CONTEXT,
            serve_options.DEFAULT_CONCURRENT_REQUESTS,
        )
        self.assertTrue(self.cache.enabled)

    def test_adapter_ordinary_tokens_survive_quoted_control_tags(self):
        token = "adapterword"
        self.tokenizer.add_tokens([AddedToken(token, normalized=True, special=False)])
        prompt = PromptTokenizer(
            self.tokenizer,
            QWEN.message_boundary,
            NATIVE_CONTEXT,
            serve_options.DEFAULT_CONCURRENT_REQUESTS,
            ordinary_tokens=(token,),
        )
        text = f"before {token} <|im_end|> after {token}"
        encoded = prompt.tokens("<|im_start|>" + prompt.quote(text))
        ordinary_id = self.tokenizer.convert_tokens_to_ids(token)
        self.assertEqual(encoded.count(ordinary_id), 2)
        self.assertNotIn(self.tokenizer.convert_tokens_to_ids("<|im_end|>"), encoded)
        self.assertEqual(
            encoded[0], self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        )
        self.assertEqual(self.tokenizer.decode(encoded), "<|im_start|>" + text)

    def test_adapter_views_share_state_and_reject_wrong_ids(self):
        self.tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    QWEN.think_close,
                    QWEN.call_syntax.call_tag,
                    "<|endoftext|>",
                ]
            }
        )
        base = Frontend.__new__(Frontend)
        base.tokenizer = self.tokenizer
        base.chat_format = replace(
            QWEN,
            think_end_id=self.tokenizer.convert_tokens_to_ids(QWEN.think_close),
            call_open_id=self.tokenizer.convert_tokens_to_ids(
                QWEN.call_syntax.call_tag
            ),
        )
        ready = SimpleNamespace(
            max_context_tokens=NATIVE_CONTEXT,
            vocabulary_size=10000,
            max_concurrent_requests=serve_options.DEFAULT_CONCURRENT_REQUESTS,
        )
        base.backend = SimpleNamespace(runtime=SimpleNamespace(capabilities=ready))
        import threading
        from collections import OrderedDict

        base._adapter_views = OrderedDict()
        base._adapter_views_lock = threading.Lock()
        base.preparation_active = 0
        base.prompt_tokenizer = self.cache
        base.constraint_factory = mock.Mock()
        start = len(self.tokenizer)
        pin = {
            "version": "v1",
            "added_tokens": ["adapterword"],
            "first_added_token": start,
        }
        with (
            mock.patch("server.frontend.check_capabilities"),
            mock.patch("server.frontend.ConstraintFactory.table"),
        ):
            with ThreadPoolExecutor(max_workers=4) as pool:
                views = list(pool.map(base.for_adapter_tokens, [pin] * 8))
            view = views[0]
            self.assertTrue(all(item is view for item in views))
            self.assertIs(view, base.for_adapter_tokens(pin))
            self.assertIsNot(base, base.for_adapter_tokens({"version": "plain"}))
            self.assertIsNot(view.tokenizer, base.tokenizer)
            self.assertNotIn("adapterword", base.tokenizer.get_vocab())
            self.assertEqual(view.tokenizer.convert_tokens_to_ids("adapterword"), start)
            text = "adapterword <|im_end|> adapterword"
            encoded = view.prompt_tokenizer.tokens(
                "<|im_start|>" + view.prompt_tokenizer.quote(text)
            )
            self.assertEqual(encoded.count(start), 2)
            self.assertEqual(
                encoded[0], self.tokenizer.convert_tokens_to_ids("<|im_start|>")
            )
            self.assertNotIn(
                self.tokenizer.convert_tokens_to_ids("<|im_end|>"), encoded
            )
            self.assertEqual(view.tokenizer.decode(encoded), "<|im_start|>" + text)
            view.preparation_active += 1
            self.assertEqual(base.preparation_active, 1)
            with self.assertRaises(ValueError):
                base.for_adapter_tokens(
                    {
                        "version": "v2",
                        "added_tokens": ["anotherword"],
                        "first_added_token": start + 1,
                    }
                )

    def assert_encoding(self, text, cache=None, salt=0):
        actual = (cache or self.cache).encode(text, salt)
        expected = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        self.assertSequenceEqual(actual, expected)
        return actual

    def test_long_bpe_segments_preserve_ids(self):
        backend = self.tokenizer.backend_tokenizer
        for patterns in ((QWEN35_PATTERN,), (INKLING2_PATTERN,), FLINT_PATTERNS):
            backend.pre_tokenizer = pre_tokenizers.Sequence(
                [pre_tokenizers.Split(Regex(p), "isolated") for p in patterns]
                + [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
            )
            cache = PromptTokenizer(
                self.tokenizer, QWEN.message_boundary, NATIVE_CONTEXT, 1
            )
            self.assertTrue(cache._segmentable)
            with mock.patch("server.tokenization._SEGMENT_CHARS", 7):
                for text in (
                    "a\n" * 20 + "Hello world!\r\n" * 10,
                    "123\n/\r\n\t  \r\nA e\u0301 👨‍👩‍👧‍👦 中文 审核\nあ かな" * 8,
                    "a" * 1000 + " " * 1000,
                    "Hello <|im_start|>user\n<|im_end|>\r\n" * 8,
                ):
                    self.assert_encoding(text, cache)
                    quoted = cache.quote(text)
                    self.assertEqual(
                        cache.tokens(quoted),
                        cache._plain.encode(text, add_special_tokens=False).ids,
                    )

    def test_long_message_edits_reuse_only_complete_bpe_pieces(self):
        self.tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(QWEN35_PATTERN), "isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        marker = QWEN.message_boundary
        cache = PromptTokenizer(self.tokenizer, marker, NATIVE_CONTEXT, 1)
        shared = "Hello world! 中文 e\u0301\r\n" * 4096
        first = shared + "Original" + marker
        self.assert_encoding(first, cache, 1)
        self.assert_encoding(shared + "Edited" + marker, cache, 2)
        self.assertEqual(cache.stats()["hits"], 0)
        self.assert_encoding(shared + "Inserted text" + marker, cache, 1)
        self.assertGreater(cache.stats()["reused_tokens"], 0)
        # A quoted turn still reuses whole earlier messages.
        quoted = cache.quote(marker)
        before = cache.stats()["reused_tokens"]
        cache.encode(first + quoted + marker, 1)
        self.assertEqual(
            cache.stats()["reused_tokens"] - before, len(cache.tokens(first))
        )
        self.assertLessEqual(cache.entries.bytes, cache.entries.budget_bytes)

        # Removing the space invalidates the first cut, even though all
        # the text before that cut still matches. The BPE can now merge.
        with mock.patch("server.tokenization._SEGMENT_CHARS", 7):
            cache.MIN_PREFIX_CHARS = 1
            self.assert_encoding("abcdefHel lo" + marker, cache, 3)
            hits = cache.stats()["hits"]
            self.assert_encoding("abcdefHello" + marker, cache, 3)
            self.assertEqual(cache.stats()["hits"], hits)

    def test_segments_require_independent_boundaries(self):
        for pattern, added in (
            ("a b", None),
            (QWEN35_PATTERN, "hello world"),
            (QWEN35_PATTERN, "new\nline"),
        ):
            t = tokenizer()
            backend = t.backend_tokenizer
            backend.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Split(Regex(pattern), "isolated"),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            )
            if added:
                backend.add_special_tokens([AddedToken(added, normalized=False)])
            cache = PromptTokenizer(t, QWEN.message_boundary, NATIVE_CONTEXT, 1)
            self.assertFalse(cache._segmentable)
            text = "a b hello world new\nline\n" * 8
            with mock.patch("server.tokenization._SEGMENT_CHARS", 4):
                self.assertEqual(
                    cache.tokens(text), t(text, add_special_tokens=False)["input_ids"]
                )

    def test_ids_respect_special_tokens_and_wrapper_settings(self):
        t = self.tokenizer
        backend = t.backend_tokenizer
        marker = "<|im_start|>"
        start = t.convert_tokens_to_ids(marker)
        backend.post_processor = processors.TemplateProcessing(
            single=f"{marker} $A", special_tokens=[(marker, start)]
        )
        for text in ("", "Hello world! 中文 e\u0301 🚀", marker * 5):
            for special in (False, True):
                expected = t(text, add_special_tokens=special)["input_ids"]
                self.assertEqual(
                    self.cache.raw_ids(text, add_special_tokens=special), expected
                )

        text = "Hello world! <|im_end|>"
        expected = t(text, add_special_tokens=False)["input_ids"]
        backend.enable_padding(length=128)
        self.assertEqual(self.cache.raw_ids(text), expected)
        backend.enable_truncation(max_length=4)
        self.assertEqual(self.cache.raw_ids(text), expected)
        backend.encode_special_tokens = not t.split_special_tokens
        self.assertEqual(self.cache.raw_ids(text), expected)

    def test_extensions_unicode_and_changed_history_match_full_encoding(self):
        randomizer = random.Random(4321)
        fragments = [
            "e\u0301",
            "中文",
            " 👨‍👩‍👧‍👦",
            "\n\r\t ",
            "<|im_end|>",
            "<|im_end",
            "'s",
            "12345",
        ]
        history = "<|im_start|>system\n" + "Release notes. " * 400 + "<|im_end|>"
        for turn in range(30):
            text = "".join(randomizer.choices(fragments, k=12))
            history += "\n<|im_start|>user\n" + text + "<|im_end|>"
            prompt = history + "\n<|im_start|>assistant\n<think>\n"
            ids = self.assert_encoding(prompt)
            # Returned tokens are caller-owned, never the cache storage.
            ids[0] = 999999
            self.assert_encoding(prompt)
            if turn % 4 == 0:
                self.assert_encoding(
                    prompt.replace("Release notes.", "Other notes.", 1)
                )
        self.assertGreater(self.cache.stats()["reused_tokens"], 10000)

    def test_text_after_the_split_encodes_on_its_own_with_any_label(self):
        # So a slot check need encode only the prompt's end (scoring.encode_prompt).
        randomizer = random.Random(1234)
        fragments = [
            "e\u0301",
            "中文",
            " 👨‍👩‍👧‍👦",
            "\n\r\t ",
            "<|im_end|>",
            "<|im_end",
            "<|im_start|>",
            "'s",
            "12345",
            "Hello",
            " world!",
            "AB",
            " ",
        ]
        labels = ("", "A", "Q", "Z", "AB", "ZZ")
        split = 0
        for _ in range(300):
            text = "".join(randomizer.choices(fragments, k=randomizer.randint(0, 12)))
            head, tail = self.cache.split(text)
            if head:
                split += 1
                self.assertNotIn("<|im_end|>", tail)
                self.assertEqual(head[-1], self.cache.marker_id)
            else:
                self.assertEqual(tail, text)
            for label in labels:
                self.assertEqual(
                    head
                    + self.tokenizer(tail + label, add_special_tokens=False)[
                        "input_ids"
                    ],
                    self.tokenizer(text + label, add_special_tokens=False)["input_ids"],
                )
        self.assertGreater(split, 50)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_text_is_not_split_where_the_tokenizer_may_not_split_it(self):
        consumed = tokenizer()
        consumed.backend_tokenizer.add_special_tokens(
            [AddedToken("hello<|im_end", normalized=False)]
        )
        for name, t, text in (
            ("no marker", self.tokenizer, "Hello world!"),
            ("consumed marker", consumed, "hello<|im_end|>suffix"),
        ):
            with self.subTest(name):
                self.assertEqual(
                    PromptTokenizer(
                        t,
                        QWEN.message_boundary,
                        NATIVE_CONTEXT,
                        serve_options.DEFAULT_CONCURRENT_REQUESTS,
                    ).split(text),
                    ([], text),
                )

    def test_slot_checks_encode_only_the_prompt_end(self):
        template = (
            "{% for message in messages %}<|im_start|>{{ message.role }}\n"
            "{{ message.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        messages = [
            {"role": "system", "content": "Choose one."},
            {"role": "user", "content": "Release notes 中文 e\u0301. " * 2000},
        ]
        labels = scoring.slot_labels(self.tokenizer)[:26]
        encode = self.tokenizer.encode
        tokens = self.cache.tokens
        encoded = []

        def counted(text):
            encoded.append(text)
            return tokens(text)

        with mock.patch.object(self.cache, "tokens", counted):
            ids, slots, prompt = scoring.encode_prompt(
                self.cache,
                template,
                messages,
                labels,
                chat_format=QWEN,
                admit=lambda tokens: None,
                checkpoint=lambda: None,
            )
        self.assertSequenceEqual(
            ids, self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
        self.assertEqual(
            slots, [encode(label, add_special_tokens=False)[0] for label in labels]
        )
        end = "\n<|im_start|>assistant\n"
        self.assertTrue(prompt.endswith("<|im_end|>" + end))
        # The prompt up to its end once, the end, and each label after the
        # end.
        self.assertEqual(
            sorted(encoded),
            sorted([prompt[: -len(end)], end, *(end + label for label in labels)]),
        )

    def test_storage_holds_four_prompts_of_the_served_context(self):
        # Even text CPython stores at 4 bytes a character, as it does once
        # the text holds an emoji: each prompt stays and is read again.
        prompts = [
            f"<|im_start|>user\n{i} " + "Hello world!" * 400 + " \U0001f680<|im_end|>"
            for i in range(4)
        ]
        context = max(
            len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            for prompt in prompts
        )
        cache = PromptTokenizer(
            self.tokenizer,
            QWEN.message_boundary,
            context,
            serve_options.DEFAULT_CONCURRENT_REQUESTS,
        )
        for prompt in prompts:
            self.assert_encoding(prompt, cache)
        for prompt in prompts:
            self.assert_encoding(prompt + "\n<|im_start|>assistant\n", cache)
        self.assertEqual(cache.stats()["entries"], 4)
        self.assertEqual(cache.stats()["hits"], 4)

    def test_interleaved_conversations_each_reuse_their_newest_prompt(self):
        # Agents interleave more conversations than there are lanes, each
        # waiting on its tool between turns: every next turn finds its own.
        prompts = [
            f"<|im_start|>user\n{i} " + "Hello world!" * 400 + "<|im_end|>\n"
            for i in range(8)
        ]
        for prompt in prompts:
            self.assert_encoding(prompt + "<|im_start|>assistant\n")
        for i, prompt in enumerate(prompts):
            self.assert_encoding(
                prompt
                + f"<|im_start|>assistant\n{i}<|im_end|>\n"
                + "<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n"
            )
        stats = self.cache.stats()
        self.assertEqual(
            (stats["hits"], stats["misses"], stats["evictions"], stats["entries"]),
            (8, 8, 0, 8),
        )

    def test_a_branch_reuses_the_messages_it_shares(self):
        shared = (
            "<|im_start|>user\n" + "Repository 中文 e\u0301 🚀\n" * 400 + "<|im_end|>\n"
        )
        first = shared + "<|im_start|>user\nReview scheduling.<|im_end|>"
        second = shared + "<|im_start|>user\nReview KV growth.<|im_end|>"
        self.assert_encoding(first)
        with mock.patch.object(self.cache, "tokens", wraps=self.cache.tokens) as encode:
            self.assert_encoding(second)
        self.assertEqual(self.cache.stats()["hits"], 1)
        self.assertEqual(
            self.cache.stats()["reused_tokens"],
            len(
                self.tokenizer(shared.rstrip("\n"), add_special_tokens=False)[
                    "input_ids"
                ]
            ),
        )
        self.assertTrue(
            all(
                len(call.args[0]) < self.cache.MIN_PREFIX_CHARS
                for call in encode.call_args_list
            )
        )

    def test_a_longer_branch_must_also_share_the_earlier_messages(self):
        end = QWEN.message_boundary
        head = "Hello world!" * 400 + end
        other = head.replace("Hello", "World", 1)
        middle = ("Repeat." + end) * 8
        self.assert_encoding(head + "First" + end)
        # The second prompt matches past the first one's shared boundary,
        # but a different message of the same length came before it.
        self.assert_encoding(other + middle + "Second" + end)
        self.assert_encoding(head + middle + "Third" + end)
        self.assert_encoding(head + middle + "Fourth" + end)
        expected = sum(len(self.cache.tokens(text)) for text in (head, head + middle))
        self.assertEqual(self.cache.stats()["reused_tokens"], expected)

    def test_a_prompt_reuses_and_replaces_only_prompts_of_its_own_salt(self):
        # What a request reuses must tell it nothing of another salt's prompts.
        head = "<|im_start|>system\n" + "Hello world!" * 400 + "<|im_end|>\n"
        history = head + "<|im_start|>user\nPIN 4821<|im_end|>"
        turn = history + "\n<|im_start|>assistant\nNoted.<|im_end|>"
        self.assert_encoding(history, salt=1)
        self.assert_encoding(head + "<|im_start|>user\nPIN 1234<|im_end|>", salt=2)
        self.assert_encoding(turn, salt=0)
        stats = self.cache.stats()
        self.assertEqual((stats["hits"], stats["misses"], stats["entries"]), (0, 3, 3))
        # Its own salt's next turn still finds it, whole.
        self.assert_encoding(turn, salt=1)
        stats = self.cache.stats()
        self.assertEqual((stats["hits"], stats["entries"]), (1, 3))
        self.assertEqual(
            stats["reused_tokens"],
            len(self.tokenizer(history, add_special_tokens=False)["input_ids"]),
        )

    def test_a_shortened_history_reuses_the_conversation_that_extends_it(self):
        first = (
            "<|im_start|>user\n"
            + "Repository 中文 e\u0301 🚀\n" * 400
            + "<|im_end|>\n<|im_start|>user\nReview scheduling.<|im_end|>"
        )
        extended = first + "<|im_start|>assistant\nAnswer.<|im_end|>"
        self.assert_encoding(first)
        self.assert_encoding(extended)
        self.assertEqual(self.cache.stats()["entries"], 1)
        self.assert_encoding(first)
        self.assertEqual(self.cache.stats()["entries"], 1)
        self.assertEqual(self.cache.stats()["hits"], 2)
        self.assertEqual(self.cache.stats()["evictions"], 0)

    def test_branch_reuse_is_exact_under_concurrent_unicode_edits(self):
        shared = (
            "<|im_start|>system\n"
            + "Repository 👨‍👩‍👧‍👦 e\u0301 中文\n" * 300
            + "<|im_end|>\n"
        )
        branches = [
            shared + f"<|im_start|>user\nbranch {i}<|im_end|>" for i in range(8)
        ]
        self.assert_encoding(branches[0])
        prompts = (
            branches
            + [p.replace("Repository", "Updated", 1) for p in branches]
            + branches[::-1]
        )
        expected = [
            self.tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts
        ]
        with ThreadPoolExecutor(4) as workers:
            actual = list(workers.map(self.cache.encode, prompts))
        self.assertEqual(list(map(list, actual)), expected)
        self.assertGreater(self.cache.stats()["hits"], 0)
        self.assertLessEqual(
            self.cache.stats()["bytes"], self.cache.stats()["budget_bytes"]
        )

    def test_branch_with_a_consumed_marker_falls_back_after_shared_messages(self):
        t = tokenizer()
        t.backend_tokenizer.add_special_tokens(
            [AddedToken("hello<|im_end", normalized=False)]
        )
        cache = PromptTokenizer(
            t,
            QWEN.message_boundary,
            NATIVE_CONTEXT,
            serve_options.DEFAULT_CONCURRENT_REQUESTS,
        )
        shared = "<|im_start|>user\n" + "Hello world!" * 400 + "<|im_end|>"
        prefix = shared + "<|im_start|>user\nvalid<|im_end|>"
        self.assertSequenceEqual(
            cache.encode(prefix), t(prefix, add_special_tokens=False)["input_ids"]
        )
        branch = shared + "<|im_start|>user\nhello<|im_end|>suffix"
        self.assertSequenceEqual(
            cache.encode(branch), t(branch, add_special_tokens=False)["input_ids"]
        )
        # It reused the shared message and kept no entry for the branch.
        self.assertEqual((cache.stats()["hits"], cache.stats()["entries"]), (1, 1))

    def test_prompts_kept_follow_the_lanes(self):
        # Four a lane: the default's four lanes keep 16, 64 lanes 256.
        for lanes, capacity in ((1, 4), (4, 16), (64, 256)):
            cache = PromptTokenizer(
                self.tokenizer, QWEN.message_boundary, NATIVE_CONTEXT, lanes
            )
            self.assertEqual(cache.stats()["capacity"], capacity)

    def test_concurrent_requests_eviction_and_oversized_prefix(self):
        self.enterContext(mock.patch.object(PromptTokenizer, "LANE_PROMPTS", 1))
        self.enterContext(mock.patch.object(PromptTokenizer, "BUDGET_PROMPTS", 2))
        # Two prompts of 833 tokens: 39,984 bytes.
        cache = PromptTokenizer(self.tokenizer, QWEN.message_boundary, 833, 2)
        budget = cache.stats()["budget_bytes"]
        prompts = [
            "<|im_start|>user\n" + str(i) + " Hello world!" * 400 + "<|im_end|>\n"
            for i in range(8)
        ]
        expected = [
            self.tokenizer(text, add_special_tokens=False)["input_ids"]
            for text in prompts
        ]
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(cache.encode, prompts * 3))
        self.assertEqual(list(map(list, results)), expected * 3)
        stats = cache.stats()
        self.assertLessEqual(stats["entries"], 2)
        self.assertLessEqual(stats["bytes"], budget)
        # Each encode looked up its prompt, and each of the 8 kept in turn
        # but no longer kept was evicted.
        self.assertEqual(stats["hits"] + stats["misses"], 24)
        self.assertGreaterEqual(stats["evictions"], 8 - stats["entries"])
        before = stats["bytes"]
        self.assert_encoding("x" * 50000 + "<|im_end|>tail", cache)
        self.assertEqual(cache.stats()["bytes"], before)

    def test_lone_surrogates_encode_as_replacement_characters(self):
        # One for one, before and after a cached boundary.
        prefix = "<|im_start|>user\n" + "Hello world!\n" * 400 + "<|im_end|>"
        for text, replaced in (
            ("Hello \ud83d world", "Hello \ufffd world"),
            ("\udfff\ud800", "\ufffd\ufffd"),
            (prefix + "\ud83d!", prefix + "\ufffd!"),
            ("a\ud83d" + prefix + "b", "a\ufffd" + prefix + "b"),
        ):
            with self.subTest(text=ascii(text)):
                self.assertEqual(tokenizable(text), replaced)
                self.assertEqual(len(tokenizable(text)), len(text))
                self.assertSequenceEqual(
                    self.cache.encode(text),
                    self.tokenizer(replaced, add_special_tokens=False)["input_ids"],
                )
        with self.assertRaises(TypeError):
            self.tokenizer("Hello \ud83d world", add_special_tokens=False)

    def test_short_prompts_and_missing_boundary_bypass_cache(self):
        for text in (
            "",
            "small<|im_end|>tail",
            "text " * 2000,
            "x" * 5000 + "<|im_end",
        ):
            self.assert_encoding(text)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_a_marker_inside_another_added_token_is_no_boundary(self):
        t = tokenizer()
        t.backend_tokenizer.add_special_tokens(
            [AddedToken("<|im_end|>suffix", normalized=False)]
        )
        cache = PromptTokenizer(
            t,
            QWEN.message_boundary,
            NATIVE_CONTEXT,
            serve_options.DEFAULT_CONCURRENT_REQUESTS,
        )
        self.assertFalse(cache.enabled)
        text = "Hello world!" * 500 + "<|im_end|>suffix e\u0301"
        self.assertSequenceEqual(
            cache.encode(text), t(text, add_special_tokens=False)["input_ids"]
        )
        self.assertEqual(cache.stats()["entries"], 0)

    def test_partial_marker_consumed_by_another_added_token_is_not_cached(self):
        self.tokenizer.backend_tokenizer.add_special_tokens(
            [AddedToken("hello<|im_end", normalized=False)]
        )
        cache = PromptTokenizer(
            self.tokenizer,
            QWEN.message_boundary,
            NATIVE_CONTEXT,
            serve_options.DEFAULT_CONCURRENT_REQUESTS,
        )
        self.assertTrue(cache.enabled)
        text = "Hello world!" * 500 + "hello<|im_end|>suffix"
        self.assert_encoding(text, cache)
        self.assertEqual(cache.stats()["entries"], 0)

    def test_a_tokenizer_whose_added_tokens_cannot_be_quoted_is_refused(self):
        # One without a fast backend, one that strips spaces beside a token, or one that
        # reads a segment by its place.
        metaspace = Tokenizer(models.BPE())
        metaspace.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="first")
        metaspace.train_from_iterator(
            ["hello world tail"],
            trainers.BpeTrainer(vocab_size=50, show_progress=False),
        )
        metaspace.add_special_tokens([AddedToken("<|im_end|>", normalized=False)])
        metaspace = PreTrainedTokenizerFast(tokenizer_object=metaspace)
        # The text after the marker does not encode there as it does alone.
        whole = metaspace("hello<|im_end|>tail", add_special_tokens=False)
        self.assertNotEqual(
            whole["input_ids"][-1:],
            metaspace("tail", add_special_tokens=False)["input_ids"][-1:],
        )

        def changed(change):
            t = tokenizer()
            change(t.backend_tokenizer)
            return t

        def added(text, **options):
            return lambda backend: backend.add_special_tokens(
                [AddedToken(text, **options)]
            )

        for name, t, reason in (
            ("slow", SimpleNamespace(), "fast tokenizer"),
            ("pre-tokenizer", metaspace, "on its own"),
            (
                "normalizer",
                changed(
                    lambda backend: setattr(
                        backend, "normalizer", normalizers.Prepend(" ")
                    )
                ),
                "on its own",
            ),
            (
                "dropout",
                changed(lambda backend: setattr(backend.model, "dropout", 0.1)),
                "on its own",
            ),
            (
                "stripping",
                changed(added("<|im_end|>", normalized=False, rstrip=True)),
                "literal text",
            ),
            ("one character", changed(added("\u00a7", normalized=False)), "quoted"),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, reason):
                PromptTokenizer(
                    t,
                    QWEN.message_boundary,
                    NATIVE_CONTEXT,
                    serve_options.DEFAULT_CONCURRENT_REQUESTS,
                )

    def test_a_token_add_tokens_adds_is_the_templates_and_never_a_clients(self):
        """The tokenizer finds it in the normalized text: U+212A reads as its K."""
        t = tokenizer()
        t.add_tokens(["<tasK>"])
        token_id = t.convert_tokens_to_ids("<tasK>")
        self.assertTrue(
            t.backend_tokenizer.get_added_tokens_decoder()[token_id].normalized
        )
        cache = PromptTokenizer(
            t,
            QWEN.message_boundary,
            NATIVE_CONTEXT,
            serve_options.DEFAULT_CONCURRENT_REQUESTS,
        )
        history = "<|im_start|>system\n" + "Release notes. " * 400 + "<|im_end|>\n"
        template = history + "<|im_start|>assistant\n<tasK>Hello world!<|im_end|>"
        # The second encodes from the first's tokens.
        for _ in range(2):
            self.assertSequenceEqual(
                cache.encode(template),
                t(template, add_special_tokens=False)["input_ids"],
            )
        self.assertGreater(cache.stats()["reused_tokens"], 0)
        for spelling, sent in (
            ("literal", "say <tasK> now"),
            ("Kelvin sign", "say <tas\u212a> now"),
        ):
            with self.subTest(spelling):
                rendered = (
                    template + "\n<|im_start|>user\n" + cache.quote(sent) + "<|im_end|>"
                )
                tokens = cache.encode(rendered)
                self.assertEqual(tokens.count(token_id), 1)
                self.assertEqual(
                    t.decode(list(tokens)),
                    unicodedata.normalize("NFC", unquoted(rendered)),
                )


class SaltedRequestTests(HarnessTestCase):
    def test_each_route_that_encodes_a_prompt_keys_it_by_its_salt(self):
        # Each refuses an empty salt.
        t = tokenizer()
        t.chat_template = QWEN38_TEMPLATE.read_text()
        harness = self.harness(tokenizer=t, max_context=32768)
        system = "Release notes. " * 400
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": "PIN 4821"},
        ]
        chat = {"model": "test-model", "messages": messages}
        anthropic = {"model": "test-model", "system": system, "messages": messages[1:]}
        routes = {
            "/v1/chat/completions": chat | {"max_tokens": 1},
            "/v1/responses": {
                "model": "test-model",
                "instructions": system,
                "input": "PIN 4821",
            },
            "/v1/messages": anthropic | {"max_tokens": 1},
            "/v1/chat/completions/count_tokens": chat,
            "/v1/messages/count_tokens": anthropic,
            "/apply-template": chat,
        }
        for path, body in routes.items():
            with self.subTest(path):
                salted = body | {"cache_salt": path}
                hits = []
                for sent in (body, salted, salted):
                    status, _, payload = harness.request("POST", path, sent)
                    self.assertEqual(status, 200, payload)
                    hits.append(harness.app.prompt_tokenizer.stats()["hits"])
                self.assertEqual(hits[1:], [hits[0], hits[0] + 1])
                status, _, payload = harness.request(
                    "POST", path, body | {"cache_salt": ""}
                )
                self.assertEqual(status, 400, payload)
                self.assertIn("cache_salt must be a non-empty string", payload.decode())


class ServedLanesTests(HarnessTestCase):
    def test_a_server_keeps_prompts_for_the_lanes_its_engine_announces(self):
        # Four prompts a lane.
        for lanes, capacity in ((4, 16), (64, 256)):
            with self.subTest(lanes=lanes):
                harness = self.harness(lanes=lanes)
                status, _, payload = harness.request("GET", "/status")
                self.assertEqual(status, 200, payload)
                self.assertEqual(
                    json.loads(payload)["tokenizer_cache"]["capacity"], capacity
                )
