import json
import unittest

from openai import OpenAI
from tokenizers import Tokenizer, decoders, models

from dev.tests.server_fixtures import (
    FakeRuntime,
    FakeTokenizer,
    Harness,
    Plan,
    byte_alphabet,
)
from server import protocol as wire


class SplitUtf8Tokenizer(FakeTokenizer):
    """Includes a 4-byte emoji split across two byte-level BPE tokens."""

    def __init__(self):
        super().__init__()
        alphabet = byte_alphabet()
        emoji = "😀".encode()
        vocabulary = {}
        for token_id in range(30):
            value = self.fragments.get(token_id, f"<unused_{token_id}>")
            token = "".join(alphabet[byte] for byte in value.encode())
            vocabulary[token] = token_id
        # Token 30 = first 2 bytes of 😀, Token 31 = last 2 bytes of 😀.
        vocabulary["".join(alphabet[byte] for byte in emoji[:2])] = 30
        vocabulary["".join(alphabet[byte] for byte in emoji[2:])] = 31
        vocabulary["[UNK]"] = 32
        backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
        backend.decoder = decoders.ByteLevel()
        self.backend_tokenizer = backend

    def decode(self, token_ids, **kwargs):
        return self.backend_tokenizer.decode(
            token_ids, skip_special_tokens=kwargs.get("skip_special_tokens", False)
        )


def sse_chunks(payload):
    events = [
        line[6:].decode() for line in payload.splitlines() if line.startswith(b"data: ")
    ]
    assert events[-1] == "[DONE]"
    return [json.loads(event) for event in events[:-1]]


class LogprobsServerTests(unittest.TestCase):
    def make_harness(self, *plans, tokenizer=None):
        runtime = FakeRuntime(*plans)
        harness = Harness(runtime, tokenizer=tokenizer or FakeTokenizer())
        self.addCleanup(harness.close)
        return harness, runtime

    def test_chat_completions_logprobs_non_streaming_and_reasoning_filter(self):
        # Fragments: 1="because ", 26="</think>", 27="answer\n".
        # ReasoningSplitter drops reasoning ("because ") and "</think>",
        # leaving only content ("answer\n") from token 27.
        lps = [
            [
                wire.TokenLogprob(
                    -0.1, (wire.TopLogprob(1, -0.1), wire.TopLogprob(4, -1.2))
                )
            ],
            [
                wire.TokenLogprob(
                    -0.2, (wire.TopLogprob(26, -0.2), wire.TopLogprob(4, -1.3))
                )
            ],
            [
                wire.TokenLogprob(
                    -0.3, (wire.TopLogprob(27, -0.3), wire.TopLogprob(14, -1.4))
                )
            ],
        ]
        harness, runtime = self.make_harness(Plan([[1], [26], [27]], logprobs=lps))
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
                "logprobs": True,
                "top_logprobs": 2,
            },
        )
        self.assertEqual(status, 200, payload)
        body = json.loads(payload)
        frame = runtime.requests[0].frame
        self.assertTrue(frame.return_logprobs)
        self.assertEqual(frame.top_logprobs, 2)
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["reasoning_content"], "because ")
        self.assertEqual(choice["message"]["content"], "answer\n")
        content_lps = choice["logprobs"]["content"]
        self.assertIsNone(choice["logprobs"]["refusal"])
        self.assertEqual(len(content_lps), 1)
        self.assertEqual(content_lps[0]["token"], "answer\n")
        self.assertAlmostEqual(content_lps[0]["logprob"], -0.3, places=5)
        self.assertEqual(content_lps[0]["bytes"], list(b"answer\n"))
        self.assertEqual(len(content_lps[0]["top_logprobs"]), 2)
        self.assertEqual(content_lps[0]["top_logprobs"][1]["token"], "first ")
        self.assertAlmostEqual(
            content_lps[0]["top_logprobs"][1]["logprob"], -1.4, places=5
        )

    def test_chat_completions_logprobs_streaming_and_openai_sdk(self):
        lps = [
            [
                wire.TokenLogprob(
                    -0.125, (wire.TopLogprob(14, -0.125), wire.TopLogprob(15, -2.0))
                )
            ],
            [
                wire.TokenLogprob(
                    -0.5, (wire.TopLogprob(15, -0.5), wire.TopLogprob(14, -1.5))
                )
            ],
        ]
        harness, _ = self.make_harness(
            Plan([[14], [15]], logprobs=lps),
            Plan([[14], [15]], logprobs=lps),
        )
        host, port = harness.server.server_address
        client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="test")
        response = client.chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "Hi"}],
            reasoning_effort="none",
            logprobs=True,
            top_logprobs=2,
        )
        self.assertEqual(response.choices[0].message.content, "first second\n")
        entries = response.choices[0].logprobs.content
        self.assertEqual([e.token for e in entries], ["first ", "second\n"])
        self.assertAlmostEqual(entries[0].logprob, -0.125, places=5)
        self.assertAlmostEqual(entries[1].logprob, -0.5, places=5)
        self.assertEqual(len(entries[0].top_logprobs), 2)

        streamed_entries = []
        streamed_text = []
        for chunk in client.chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "Hi"}],
            reasoning_effort="none",
            logprobs=True,
            top_logprobs=2,
            stream=True,
        ):
            choice = chunk.choices[0]
            if choice.delta.content:
                streamed_text.append(choice.delta.content)
            if choice.logprobs and choice.logprobs.content:
                streamed_entries.extend(choice.logprobs.content)
        self.assertEqual("".join(streamed_text), "first second\n")
        self.assertEqual([e.token for e in streamed_entries], ["first ", "second\n"])
        self.assertAlmostEqual(streamed_entries[0].logprob, -0.125, places=5)
        self.assertAlmostEqual(streamed_entries[1].logprob, -0.5, places=5)

    def test_chat_completions_split_utf8_preserves_raw_bytes(self):
        emoji = "😀".encode()
        lps = [
            [wire.TokenLogprob(-0.2, ()), wire.TokenLogprob(-0.3, ())],
        ]
        harness, _ = self.make_harness(
            Plan([[30, 31]], logprobs=lps), tokenizer=SplitUtf8Tokenizer()
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "none",
                "logprobs": True,
            },
        )
        self.assertEqual(status, 200, payload)
        body = json.loads(payload)
        self.assertEqual(body["choices"][0]["message"]["content"], "😀")
        entries = body["choices"][0]["logprobs"]["content"]
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["bytes"], list(emoji[:2]))
        self.assertEqual(entries[1]["bytes"], list(emoji[2:]))

    def test_chat_completions_logprobs_validation(self):
        harness, runtime = self.make_harness()
        cases = (
            ({"logprobs": 0}, "logprobs must be a boolean"),
            ({"logprobs": "true"}, "logprobs must be a boolean"),
            ({"top_logprobs": 2}, "top_logprobs requires logprobs to be true"),
            (
                {"logprobs": False, "top_logprobs": 1},
                "top_logprobs requires logprobs to be true",
            ),
            (
                {"logprobs": True, "top_logprobs": -1},
                "top_logprobs must be an integer between 0 and 20",
            ),
            (
                {"logprobs": True, "top_logprobs": 21},
                "top_logprobs must be an integer between 0 and 20",
            ),
            (
                {"logprobs": True, "top_logprobs": True},
                "top_logprobs must be an integer between 0 and 20",
            ),
        )
        for fields, message in cases:
            with self.subTest(fields=fields):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "Hi"}],
                        **fields,
                    },
                )
                self.assertEqual(status, 400, payload)
                self.assertEqual(json.loads(payload)["error"]["message"], message)
        self.assertEqual(runtime.requests, [])

    def test_text_completions_logprobs_non_streaming_streaming_and_stop(self):
        lps = [
            [
                wire.TokenLogprob(
                    -0.1, (wire.TopLogprob(14, -0.1), wire.TopLogprob(4, -1.0))
                )
            ],
            [
                wire.TokenLogprob(
                    -0.2, (wire.TopLogprob(15, -0.2), wire.TopLogprob(4, -2.0))
                )
            ],
            [
                wire.TokenLogprob(
                    -0.3, (wire.TopLogprob(4, -0.3), wire.TopLogprob(14, -3.0))
                )
            ],
        ]
        harness, runtime = self.make_harness(
            Plan([[14], [15]], logprobs=lps[:2]),
            Plan([[14], [15]], logprobs=lps[:2]),
            Plan([[14], [15], [4]], logprobs=lps, delay=0.01),
            Plan([[14]], logprobs=[[wire.TokenLogprob(-0.1, ())]]),
        )
        host, port = harness.server.server_address
        client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="test")
        # Non-streaming with logprobs=2
        res = client.completions.create(
            model="test-model", prompt="once", logprobs=2, max_tokens=4
        )
        lp = res.choices[0].logprobs
        self.assertEqual(lp.tokens, ["first ", "second\n"])
        self.assertEqual(lp.text_offset, [0, 6])
        self.assertAlmostEqual(lp.token_logprobs[0], -0.1, places=5)
        self.assertAlmostEqual(lp.token_logprobs[1], -0.2, places=5)
        self.assertEqual(set(lp.top_logprobs[0].keys()), {"first ", "plain answer\n"})
        self.assertTrue(runtime.requests[0].frame.return_logprobs)
        self.assertEqual(runtime.requests[0].frame.top_logprobs, 2)

        # Streaming with logprobs=2
        status, _, payload = harness.request(
            "POST",
            "/v1/completions",
            {
                "model": "test-model",
                "prompt": "once",
                "logprobs": 2,
                "max_tokens": 4,
                "stream": True,
            },
        )
        self.assertEqual(status, 200, payload)
        chunks = sse_chunks(payload)
        tokens = []
        offsets = []
        for chunk in chunks[:-1]:
            clp = chunk["choices"][0]["logprobs"]
            if clp is not None:
                tokens.extend(clp["tokens"])
                offsets.extend(clp["text_offset"])
        self.assertEqual(tokens, ["first ", "second\n"])
        self.assertEqual(offsets, [0, 6])
        self.assertIsNone(chunks[-1]["choices"][0]["logprobs"])

        # Stop sequence drops post-stop tokens
        res_stop = client.completions.create(
            model="test-model", prompt="once", logprobs=2, stop=["second"]
        )
        self.assertEqual(res_stop.choices[0].text, "first ")
        self.assertEqual(res_stop.choices[0].logprobs.tokens, ["first "])

        # logprobs=0 returns token_logprobs without top_logprobs list
        res_zero = client.completions.create(
            model="test-model", prompt="once", logprobs=0
        )
        self.assertEqual(res_zero.choices[0].logprobs.tokens, ["first "])
        self.assertIsNone(res_zero.choices[0].logprobs.top_logprobs)

    def test_responses_logprobs_non_streaming_and_streaming(self):
        lps = [
            [
                wire.TokenLogprob(
                    -0.15, (wire.TopLogprob(14, -0.15), wire.TopLogprob(15, -1.8))
                )
            ],
            [
                wire.TokenLogprob(
                    -0.35, (wire.TopLogprob(15, -0.35), wire.TopLogprob(14, -1.9))
                )
            ],
        ]
        harness, runtime = self.make_harness(
            Plan([[14], [15]], logprobs=lps),
            Plan([[14], [15]], logprobs=lps),
        )
        host, port = harness.server.server_address
        client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="test")
        # Non-streaming Responses with include + top_logprobs
        resp = client.responses.create(
            model="test-model",
            input="Hi",
            reasoning={"effort": "none"},
            include=["message.output_text.logprobs"],
            top_logprobs=2,
        )
        self.assertTrue(runtime.requests[0].frame.return_logprobs)
        self.assertEqual(runtime.requests[0].frame.top_logprobs, 2)
        part = resp.output[0].content[0]
        self.assertEqual(part.text, "first second\n")
        self.assertEqual([e.token for e in part.logprobs], ["first ", "second\n"])
        self.assertAlmostEqual(part.logprobs[0].logprob, -0.15, places=5)
        self.assertEqual(len(part.logprobs[0].top_logprobs), 2)

        # Streaming Responses
        delta_tokens = []
        done_tokens = []
        for event in client.responses.create(
            model="test-model",
            input="Hi",
            reasoning={"effort": "none"},
            include=["message.output_text.logprobs"],
            top_logprobs=2,
            stream=True,
        ):
            if event.type == "response.output_text.delta":
                delta_tokens.extend(e.token for e in (event.logprobs or []))
            elif event.type == "response.output_text.done":
                done_tokens = [e.token for e in (event.logprobs or [])]
        self.assertEqual(delta_tokens, ["first ", "second\n"])
        self.assertEqual(done_tokens, ["first ", "second\n"])

    def test_text_completions_echo_prompt_logprobs_and_streaming(self):
        class EchoTokenizer(FakeTokenizer):
            def __len__(self):
                return 32

            def __call__(self, text, **kwargs):
                return {"input_ids": [14, 15]}

        prompt_lps = [
            wire.TokenLogprob(
                -0.75, (wire.TopLogprob(15, -0.75), wire.TopLogprob(4, -1.5))
            ),
        ]
        gen_lps = [
            [
                wire.TokenLogprob(
                    -0.1, (wire.TopLogprob(14, -0.1), wire.TopLogprob(4, -1.0))
                )
            ],
            [
                wire.TokenLogprob(
                    -0.2, (wire.TopLogprob(15, -0.2), wire.TopLogprob(4, -2.0))
                )
            ],
        ]
        # Prompt token IDs [14, 15] -> fragments "first ", "second\n" (len 6, 7).
        # Generated tokens [14], [15] -> "first ", "second\n".
        harness, runtime = self.make_harness(
            Plan([[14], [15]], logprobs=gen_lps, prompt_logprobs=prompt_lps),
            Plan([[14], [15]], logprobs=gen_lps, prompt_logprobs=prompt_lps),
            Plan([[14]], logprobs=[[wire.TokenLogprob(-0.1, ())]]),
            Plan([[14]]),
            Plan([[14]], logprobs=[[wire.TokenLogprob(-0.1, ())]]),
            tokenizer=EchoTokenizer(),
        )
        host, port = harness.server.server_address
        client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="test")

        # 1. Non-streaming echo=True + logprobs=2
        res = client.completions.create(
            model="test-model",
            prompt=[14, 15],
            echo=True,
            logprobs=2,
            max_tokens=4,
        )
        self.assertTrue(runtime.requests[0].frame.echo_prompt_logprobs)
        self.assertEqual(res.choices[0].text, "first second\nfirst second\n")
        lp = res.choices[0].logprobs
        self.assertEqual(lp.tokens, ["first ", "second\n", "first ", "second\n"])
        self.assertEqual(lp.text_offset, [0, 6, 13, 19])
        self.assertIsNone(lp.token_logprobs[0])
        self.assertAlmostEqual(lp.token_logprobs[1], -0.75, places=5)
        self.assertAlmostEqual(lp.token_logprobs[2], -0.1, places=5)
        self.assertAlmostEqual(lp.token_logprobs[3], -0.2, places=5)
        self.assertIsNone(lp.top_logprobs[0])
        self.assertEqual(set(lp.top_logprobs[1].keys()), {"second\n", "plain answer\n"})
        self.assertEqual(set(lp.top_logprobs[2].keys()), {"first ", "plain answer\n"})

        # 2. Streaming echo=True + logprobs=2
        status, _, payload = harness.request(
            "POST",
            "/v1/completions",
            {
                "model": "test-model",
                "prompt": [14, 15],
                "echo": True,
                "logprobs": 2,
                "max_tokens": 4,
                "stream": True,
            },
        )
        self.assertEqual(status, 200, payload)
        chunks = sse_chunks(payload)
        stream_text = "".join(c["choices"][0]["text"] for c in chunks)
        self.assertEqual(stream_text, "first second\nfirst second\n")
        stream_tokens = []
        stream_lps = []
        stream_offsets = []
        stream_tops = []
        for chunk in chunks[:-1]:
            clp = chunk["choices"][0]["logprobs"]
            if clp is not None:
                stream_tokens.extend(clp["tokens"])
                stream_lps.extend(clp["token_logprobs"])
                stream_offsets.extend(clp["text_offset"])
                stream_tops.extend(clp["top_logprobs"])
        self.assertEqual(stream_tokens, ["first ", "second\n", "first ", "second\n"])
        self.assertEqual(stream_offsets, [0, 6, 13, 19])
        self.assertIsNone(stream_lps[0])
        self.assertAlmostEqual(stream_lps[1], -0.75, places=5)
        self.assertAlmostEqual(stream_lps[2], -0.1, places=5)
        self.assertAlmostEqual(stream_lps[3], -0.2, places=5)
        self.assertIsNone(stream_tops[0])

        # 3. Single-token prompt with echo=True + logprobs=0 (no PromptLogprobsEvent)
        res_single = client.completions.create(
            model="test-model",
            prompt=[14],
            echo=True,
            logprobs=0,
            max_tokens=1,
        )
        self.assertFalse(runtime.requests[2].frame.echo_prompt_logprobs)
        self.assertEqual(res_single.choices[0].text, "first first ")
        self.assertEqual(res_single.choices[0].logprobs.tokens, ["first ", "first "])
        self.assertEqual(res_single.choices[0].logprobs.text_offset, [0, 6])
        self.assertIsNone(res_single.choices[0].logprobs.token_logprobs[0])
        self.assertAlmostEqual(
            res_single.choices[0].logprobs.token_logprobs[1], -0.1, places=5
        )
        self.assertIsNone(res_single.choices[0].logprobs.top_logprobs)

        # 4. echo=True without logprobs (echoes prompt text only)
        res_echo_only = client.completions.create(
            model="test-model",
            prompt=[14, 15],
            echo=True,
            max_tokens=1,
        )
        self.assertFalse(runtime.requests[3].frame.return_logprobs)
        self.assertFalse(runtime.requests[3].frame.echo_prompt_logprobs)
        self.assertEqual(res_echo_only.choices[0].text, "first second\nfirst ")
        self.assertIsNone(res_echo_only.choices[0].logprobs)

        # 5. String prompt with echo=True + logprobs=1
        res_str = client.completions.create(
            model="test-model",
            prompt="hello",
            echo=True,
            logprobs=1,
            max_tokens=1,
        )
        self.assertTrue(res_str.choices[0].text.startswith("hello"))
        self.assertIsNone(res_str.choices[0].logprobs.token_logprobs[0])

    def test_mid_token_stop_sequence_preserves_emitted_prefix_logprob(self):
        # Token 14 = "first ", token 15 = "second\n"; stop="\n" cuts inside token 15,
        # emitting "first second". Token 15's logprob must be preserved, not dropped.
        harness, _runtime = self.make_harness(
            Plan(
                [[14], [15], [14]],
                logprobs=[
                    [wire.TokenLogprob(-0.1, (wire.TopLogprob(14, -0.1),))],
                    [wire.TokenLogprob(-0.2, (wire.TopLogprob(15, -0.2),))],
                    [wire.TokenLogprob(-0.3, (wire.TopLogprob(14, -0.3),))],
                ],
            )
        )
        host, port = harness.server.server_address
        client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="test")

        res = client.completions.create(
            model="test-model",
            prompt="hi",
            logprobs=1,
            stop=["\n"],
            max_tokens=4,
        )
        self.assertEqual(res.choices[0].text, "first second")
        self.assertEqual(res.choices[0].finish_reason, "stop")
        lp = res.choices[0].logprobs
        self.assertEqual(lp.tokens, ["first ", "second\n"])
        self.assertEqual(lp.text_offset, [0, 6])
        self.assertAlmostEqual(lp.token_logprobs[0], -0.1, places=5)
        self.assertAlmostEqual(lp.token_logprobs[1], -0.2, places=5)

    def test_multi_token_stop_preserves_partially_emitted_prefix_logprob(self):
        # stop=["d\nf"] spans across token 15 ("second\n") and token 14 ("first ").
        # On token 15, "secon" is emitted while "d\n" is held; on token 14, the stop
        # matches with 0 new characters to emit. Token 15's logprob must be kept.
        harness, _runtime = self.make_harness(
            Plan(
                [[15], [14]],
                logprobs=[
                    [wire.TokenLogprob(-0.25, (wire.TopLogprob(15, -0.25),))],
                    [wire.TokenLogprob(-0.5, (wire.TopLogprob(14, -0.5),))],
                ],
            )
        )
        host, port = harness.server.server_address
        client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="test")

        res = client.completions.create(
            model="test-model",
            prompt="hi",
            logprobs=1,
            stop=["d\nf"],
            max_tokens=4,
        )
        self.assertEqual(res.choices[0].text, "secon")
        self.assertEqual(res.choices[0].finish_reason, "stop")
        lp = res.choices[0].logprobs
        self.assertEqual(lp.tokens, ["second\n"])
        self.assertAlmostEqual(lp.token_logprobs[0], -0.25, places=5)

    def test_content_starting_with_think_close_substring_and_spelled_tag(self):
        from server.output import SPELLED_TAG_MARK
        from server.server import _ContentLogprobAligner

        aligner = _ContentLogprobAligner()
        lp_think = wire.TokenLogprob(-0.9, ())
        lp_close = wire.TokenLogprob(-0.8, ())
        lp_nl = wire.TokenLogprob(-0.7, ())
        lp_t = wire.TokenLogprob(-0.1, ())
        lp_spelled = wire.TokenLogprob(-0.2, ())
        # Reasoning "ok" (0..2), structural "</think>" (2..10, tag_len=8), "\n\n" (10..12),
        # content "t" (12..13), spelled tag "<" + MARK + "/think>" (13..21 unmarked).
        aligner.add("ok", [(1, lp_think, 0, 2)])
        aligner.skip("ok")
        aligner.add("</think>", [(2, lp_close, 2, 10)], tag_len=8)
        aligner.add("\n\n", [(3, lp_nl, 10, 12)])
        aligner.add("t", [(4, lp_t, 12, 13)])
        aligner.add(f"<{SPELLED_TAG_MARK}/think>", [(5, lp_spelled, 13, 21)])

        m1 = aligner.take("t", strip_newlines=True)
        self.assertEqual(m1, [(4, lp_t, 12)])
        m2 = aligner.take("</think>")
        self.assertEqual(m2, [(5, lp_spelled, 13)])

    def test_echo_prompt_records_split_utf8_emoji_and_bos_offsets(self):
        from types import SimpleNamespace

        from server.dialects.openai import _echo_prompt_records

        # Simulate a ByteLevel BPE tokenizer where BOS=1 ("<|bos|>"),
        # 2="hi", 3=b"\xf0\x9f" (first 2 bytes of 😀), 4=b"\x98\x80" (last 2 bytes), 5="!"
        byte_enc = {}
        from server.tokenization import _BYTE_DECODER

        for ch, b in _BYTE_DECODER.items():
            byte_enc[b] = ch

        def to_bpe(raw: bytes) -> str:
            return "".join(byte_enc[b] for b in raw)

        class SplitUtf8Backend:
            class Decoder:
                def __getstate__(self):
                    return '{"type": "ByteLevel"}'

            decoder = Decoder()

            def get_added_tokens_decoder(self):
                return {1: SimpleNamespace(content="<|bos|>")}

            def id_to_token(self, tid):
                return {
                    2: to_bpe(b"hi"),
                    3: to_bpe(b"\xf0\x9f"),
                    4: to_bpe(b"\x98\x80"),
                    5: to_bpe(b"!"),
                }[tid]

        tok = SimpleNamespace(backend_tokenizer=SplitUtf8Backend())
        lp_map = {i: wire.TokenLogprob(-0.1 * i, ()) for i in range(1, 5)}
        job = SimpleNamespace(prompt_tokens=(1, 2, 3, 4, 5), echo_prompt_text="hi😀!")
        echo_text, records, echo_len = _echo_prompt_records(tok, job, lp_map)
        self.assertEqual(echo_text, "hi😀!")
        self.assertEqual(echo_len, 4)
        # BOS=0, "hi"=0, half1=2, half2=2, "!"=3 (exact char index in "hi😀!")
        self.assertEqual([off for _, _, off in records], [0, 0, 2, 2, 3])


if __name__ == "__main__":
    unittest.main()
