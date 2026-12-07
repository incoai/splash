import random
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from tokenizers import Tokenizer, decoders, models

from dev.tests.server_fixtures import READY, FakeRuntime, byte_alphabet, make_job
from server import backend as backend_api
from server.chat_format import INKLING2, QWEN, THINK_END, THINK_START
from server.opencc_filter import (
    OpenCCConverter,
    OpenCCError,
    OpenCCStreamFilter,
    libopencc_available,
    open_converter,
)
from server.output import SPELLED_TAG_MARK, ReasoningSplitter, unmark


class FakeGreedyConverter:
    """Deterministic greedy longest-match converter mimicking OpenCC phrases."""

    def __init__(self):
        self.calls = []
        self.rules = {
            "皇后": "皇后",
            "太后": "太后",
            "王后": "王后",
            "后来": "後來",
            "后山": "後山",
            "后": "後",
            "来": "來",
            "胜": "勝",
            "发": "發",
            "碎发": "碎髮",
            "极": "極",
            "L型": "L形",
        }
        self._max_len = max(len(k) for k in self.rules)

    def convert(self, text: str) -> str:
        self.calls.append(text)
        out = []
        i = 0
        while i < len(text):
            for length in range(min(self._max_len, len(text) - i), 0, -1):
                sub = text[i : i + length]
                if sub in self.rules:
                    out.append(self.rules[sub])
                    i += length
                    break
            else:
                out.append(text[i])
                i += 1
        return "".join(out)


class _TaggedFakeTokenizer:
    """Real ByteLevel Tokenizer with dense token IDs and custom special tags."""

    def __init__(self, tokens: list[str], special_tags: set[str]):
        alphabet = byte_alphabet()
        vocabulary = {"[UNK]": 0}
        self.ids = {}
        for text in tokens:
            if text in special_tags:
                key = text
            else:
                key = "".join(alphabet[b] for b in text.encode("utf-8"))
            if key not in vocabulary:
                vocabulary[key] = len(vocabulary)
            self.ids[text] = vocabulary[key]
        self.backend_tokenizer = Tokenizer(
            models.WordLevel(vocabulary, unk_token="[UNK]")
        )
        if special_tags:
            self.backend_tokenizer.add_special_tokens(sorted(special_tags))
        self.backend_tokenizer.decoder = decoders.ByteLevel()

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return self.backend_tokenizer.decode(
            ids, skip_special_tokens=skip_special_tokens
        )


class OpenCCStreamFilterTests(unittest.TestCase):
    def test_zero_delay_for_ascii_code_punctuation_and_kana(self):
        conv = FakeGreedyConverter()
        filt = OpenCCStreamFilter(conv)

        # Pure ASCII bypasses converter calls completely when non-key boundaries end chunks.
        self.assertEqual(filt.feed("Hello, world!\n"), "Hello, world!\n")
        self.assertEqual(
            filt.feed("def f(x): return x + 1\n"), "def f(x): return x + 1\n"
        )
        self.assertEqual(conv.calls, [])

        # CJK clause followed by punctuation flushes immediately.
        self.assertEqual(filt.feed("皇"), "")
        self.assertEqual(filt.feed("后，"), "皇后，")

        # Kana is a safe boundary so preceding Han emits immediately.
        self.assertEqual(filt.feed("后"), "")
        self.assertEqual(filt.feed("は"), "後は")

        # Emoji ends buffered Han immediately as well.
        self.assertEqual(filt.feed("后🎉"), "後🎉")
        self.assertEqual(filt.flush(), "")

    def test_matches_one_shot_across_arbitrary_splits_and_long_runs(self):
        samples = [
            "皇后后来在后山。",
            "太后与王后，后来看到碎发。",
            "L型零件极好，发丝如雪，胜过从前。",
            "后" * 35 + "山" + "来" * 40 + "了。" + "皇" * 20 + "后",
        ]
        for text in samples:
            conv = FakeGreedyConverter()
            expected = conv.convert(text)
            for chunk_size in (1, 2, 3, 7):
                filt = OpenCCStreamFilter(conv)
                chunks = [
                    filt.feed(text[i : i + chunk_size])
                    for i in range(0, len(text), chunk_size)
                ]
                chunks.append(filt.flush())
                self.assertEqual("".join(chunks), expected)

        # Unbroken long uppercase ASCII run triggers bounded buffer flush without convert().
        ascii_conv = FakeGreedyConverter()
        filt = OpenCCStreamFilter(ascii_conv)
        long_caps = "A" * 80
        out = filt.feed(long_caps) + filt.flush()
        self.assertEqual(out, long_caps)
        self.assertEqual(ascii_conv.calls, [])

    def test_tool_call_payload_stays_verbatim(self):
        conv = FakeGreedyConverter()
        filt = OpenCCStreamFilter(
            conv, call_open="<tool_call>", call_close="</tool_call>"
        )
        out = [filt.feed("后来"), filt.flush()]
        filt.notify_tag("<tool_call>")
        out.append("<tool_call>")
        out.append(filt.feed('{"path": "后山/碎发.txt"}'))
        filt.notify_tag("</tool_call>")
        out.append("</tool_call>")
        out.append(filt.feed("后来。"))
        out.append(filt.flush())
        self.assertEqual(
            "".join(out),
            '後來<tool_call>{"path": "后山/碎发.txt"}</tool_call>後來。',
        )


class CallbackStreamerOpenCCTests(unittest.TestCase):
    def test_qwen_think_content_and_tool_call_boundaries(self):
        xml_payload = "\n<function=read>\n<parameter=path>\n后山/碎发.txt\n</parameter>\n</function>\n"
        tokens = [
            "之",
            "后",
            THINK_END,
            "皇",
            "后",
            "，",
            "后",
            "山",
            "<tool_call>",
            xml_payload,
            "</tool_call>",
            "极",
            "好",
            "。",
        ]
        tok = _TaggedFakeTokenizer(tokens, {THINK_END, "<tool_call>", "</tool_call>"})
        conv = FakeGreedyConverter()
        chunks = []
        streamer = backend_api.CallbackStreamer(
            tok,
            chunks.append,
            tags=QWEN.tags,
            opencc=conv,
            call_tags=backend_api._call_tags_for(QWEN),
        )
        for text in tokens:
            streamer.put_tokens([tok.ids[text]])
        streamer.end()

        joined = "".join(chunks)
        self.assertEqual(
            joined,
            f"之後</think>皇后，後山<tool_call>{xml_payload}</tool_call>極好。",
        )
        splitter = ReasoningSplitter(True, True, QWEN)
        parts = [p for chunk in chunks for p in splitter.put(chunk)] + splitter.finish()
        reasoning = "".join(t for k, t in parts if k == "reasoning_content")
        self.assertEqual(reasoning, "之後")

    def test_spelled_tag_inside_opencc_stream_is_marked(self):
        tokens = ["后", "<", "think>", "山"]
        tok = _TaggedFakeTokenizer(tokens, {THINK_START, THINK_END})
        conv = FakeGreedyConverter()
        chunks = []
        streamer = backend_api.CallbackStreamer(
            tok,
            chunks.append,
            tags=QWEN.tags,
            opencc=conv,
            call_tags=backend_api._call_tags_for(QWEN),
        )
        for text in tokens:
            streamer.put_tokens([tok.ids[text]])
        streamer.end()
        raw = "".join(chunks)
        self.assertIn(f"<{SPELLED_TAG_MARK}think>", raw)
        self.assertEqual(unmark(raw), "後<think>山")

    def test_inkling2_tool_json_verbatim_while_text_converted(self):
        json_payload = '{"name":"read","args":{"q":"后山/碎发"}}'
        tokens = [
            "<|message_model|>",
            "<|content_text|>",
            "后",
            "来",
            "<|end_message|>",
            "read",
            "<|content_invoke_tool_json|>",
            json_payload,
        ]
        tok = _TaggedFakeTokenizer(tokens, set(INKLING2.tags))
        conv = FakeGreedyConverter()
        chunks = []
        streamer = backend_api.CallbackStreamer(
            tok,
            chunks.append,
            tags=INKLING2.tags,
            opencc=conv,
            call_tags=backend_api._call_tags_for(INKLING2),
        )
        seq = [
            "<|message_model|>",
            "<|content_text|>",
            "后",
            "来",
            "<|end_message|>",
            "<|message_model|>",
            "read",
            "<|content_invoke_tool_json|>",
            json_payload,
            "<|end_message|>",
        ]
        for text in seq:
            streamer.put_tokens([tok.ids[text]])
        streamer.end()
        self.assertEqual(
            "".join(chunks),
            f"<|message_model|><|content_text|>後來<|end_message|>"
            f"<|message_model|>read<|content_invoke_tool_json|>{json_payload}<|end_message|>",
        )

    def test_stop_sequence_flushes_opencc_cleanly(self):
        tokens = ["后", "山", "STOP", "后", "来"]
        tok = _TaggedFakeTokenizer(tokens, set())
        conv = FakeGreedyConverter()
        chunks = []
        streamer = backend_api.CallbackStreamer(
            tok,
            chunks.append,
            stop_sequences=("STOP",),
            opencc=conv,
        )
        for text in tokens:
            streamer.put_tokens([tok.ids[text]])
        streamer.end()
        self.assertEqual("".join(chunks), "後山")
        self.assertEqual(streamer.stop_sequence, "STOP")

    def test_convert_failure_raises_opencc_error(self):
        conv = OpenCCConverter.__new__(OpenCCConverter)
        conv._lock = threading.Lock()
        conv._py_converter = None
        conv._handle = 1
        conv._lib = SimpleNamespace(
            opencc_convert_utf8=lambda *_a: 0,
            opencc_error=lambda: b"mock convert failure",
        )
        with self.assertRaisesRegex(OpenCCError, "mock convert failure"):
            conv.convert("皇后")

    def test_native_backend_bypasses_opencc_for_structured_json(self):
        captured = {}

        class _CapturingStreamer:
            def __init__(self, *args, **kwargs):
                captured["kwargs"] = kwargs
                self.stop_sequence = None

            def put_tokens(self, _tokens):
                pass

            def end(self):
                pass

        fake_rt = FakeRuntime(manual=True)
        fake_rt.capabilities = READY
        tok = SimpleNamespace(
            backend_tokenizer=None,
            decode=lambda _ids, **_kw: "",
            convert_tokens_to_ids=lambda _t: None,
        )
        conv = FakeGreedyConverter()
        backend = backend_api.NativeBackend(
            fake_rt, tok, lambda _rec: None, opencc=conv
        )
        self.addCleanup(backend.close)

        # Unstructured request enables opencc.
        plain_job = make_job()
        plain_job.chat_format = QWEN
        with mock.patch.object(backend_api, "CallbackStreamer", _CapturingStreamer):
            backend.submit(plain_job)
        self.assertIs(captured["kwargs"].get("opencc"), conv)

        # Structured response_format bypasses opencc so schema keys stay intact.
        captured.clear()
        json_job = make_job()
        json_job.chat_format = QWEN
        json_job.response_format = {"type": "json_schema"}
        with mock.patch.object(backend_api, "CallbackStreamer", _CapturingStreamer):
            backend.submit(json_job)
        self.assertNotIn("opencc", captured["kwargs"])


@unittest.skipUnless(libopencc_available(), "libopencc shared library not installed")
class LiveLibOpenCCTests(unittest.TestCase):
    def test_s2tw_regressions_and_royal_terms(self):
        with open_converter("s2tw") as conv:
            text = (
                "他站在后山，后来白衣胜雪，额前碎发随风扬起，真是极好。"
                "皇后、太后、王后、母后、影后、歌后、后羿都在。"
            )
            expected = (
                "他站在後山，後來白衣勝雪，額前碎髮隨風揚起，真是極好。"
                "皇后、太后、王后、母后、影后、歌后、后羿都在。"
            )
            self.assertEqual(conv.convert(text), expected)
            for size in (1, 2, 3, 5):
                filt = OpenCCStreamFilter(conv)
                streamed = (
                    "".join(
                        filt.feed(text[i : i + size]) for i in range(0, len(text), size)
                    )
                    + filt.flush()
                )
                self.assertEqual(streamed, expected)

    def test_s2tw_and_s2twp_random_chunk_equivalence(self):
        sample = (
            "后来他在皇后御花园的后山练剑，白衣胜雪，碎发微扬，软件与互联网服务极好，"
            "中文和English混合123，干支丑时吃饭。"
        )
        rng = random.Random(42)
        for config in ("s2tw", "s2twp"):
            with open_converter(config) as conv:
                expected = conv.convert(sample)
                for _ in range(15):
                    filt = OpenCCStreamFilter(conv)
                    pieces = []
                    idx = 0
                    while idx < len(sample):
                        step = rng.randint(1, 4)
                        pieces.append(filt.feed(sample[idx : idx + step]))
                        idx += step
                    pieces.append(filt.flush())
                    self.assertEqual("".join(pieces), expected, config)

    def test_invalid_config_raises_opencc_error(self):
        with self.assertRaises(OpenCCError):
            open_converter("/nonexistent/opencc/missing_config.json")


if __name__ == "__main__":
    unittest.main()
