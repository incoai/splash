"""Cohere Transcribe 2's transcription frontend: WAV and converted audio
decoding, long-audio chunking and joining, multipart parsing, and the HTTP
endpoint with an in-process fake engine backend (no model weights)."""

import http.client
import io
import itertools
import json
import struct
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from server import diagnostics, transcribe
from server.errors import APIError
from server.origins import parse_origin


def pcm16_wav(samples, rate=16000):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(
            np.clip(samples * 32767.0, -32768, 32767).astype("<i2").tobytes()
        )
    return stream.getvalue()


def float32_wav(samples, rate=16000):
    payload = np.asarray(samples, dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    chunks = [
        b"fmt " + struct.pack("<I", len(fmt)) + fmt,
        b"data" + struct.pack("<I", len(payload)) + payload,
    ]
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def multipart(fields, files):
    boundary = "----splashtestboundary"
    pieces = []
    for name, value in fields.items():
        pieces.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    for name, (filename, content_type, data) in files.items():
        pieces.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"; '
                f'filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode()
            + data
            + b"\r\n"
        )
    pieces.append(f"--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", b"".join(pieces)


class TranscriptionHelpersTests(unittest.TestCase):
    def test_pcm_and_float_wav_decode_to_16k_mono(self):
        samples = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
        for data in (pcm16_wav(samples), float32_wav(samples)):
            decoded = transcribe.decode_audio(data, "audio.wav")
            self.assertEqual(decoded.shape, samples.shape)
            self.assertEqual(decoded.dtype, np.float32)
            np.testing.assert_allclose(decoded, samples, atol=1e-4)

    def test_multichannel_wav_is_averaged(self):
        left = np.full(160, 0.5, dtype=np.float32)
        right = np.full(160, -0.25, dtype=np.float32)
        stream = io.BytesIO()
        with wave.open(stream, "wb") as output:
            output.setnchannels(2)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(
                np.stack([left, right], axis=1)
                .reshape(-1)
                .__mul__(32767)
                .astype("<i2")
                .tobytes()
            )
        decoded = transcribe.decode_audio(stream.getvalue(), "stereo.wav")
        self.assertEqual(decoded.shape, (160,))
        np.testing.assert_allclose(decoded, 0.125, atol=1e-4)

    def test_empty_or_garbage_audio_is_refused(self):
        for data, name in ((b"", "a.wav"), (b"not audio at all", "a.mp3")):
            with self.subTest(name=name):
                with self.assertRaises(APIError) as caught:
                    transcribe.decode_audio(data, name)
                self.assertEqual(caught.exception.status, 400)

    def test_empty_wav_decodes_to_empty_samples(self):
        decoded = transcribe.decode_audio(pcm16_wav(np.zeros(0)), "empty.wav")
        self.assertEqual(decoded.shape, (0,))

    def test_truncated_pcm_frames_fall_back_to_converter(self):
        data = pcm16_wav(np.zeros(160))[:-1]
        with mock.patch.object(
            transcribe, "_convert_with_afconvert", return_value=None
        ):
            with self.assertRaises(APIError) as caught:
                transcribe.decode_audio(data, "truncated.wav")
        self.assertEqual(caught.exception.status, 400)

    def test_long_audio_splits_at_quiet_points_within_35s(self):
        rate = 16000
        samples = np.ones(80 * rate, dtype=np.float32) * 0.2
        # A quiet stretch before the first 35 s boundary (at 30 s) is chosen.
        samples[30 * rate : 30 * rate + 1600] = 0.0
        chunks = transcribe.split_audio_chunks(samples)
        self.assertEqual(sum(len(chunk) for chunk in chunks), len(samples))
        self.assertTrue(all(len(chunk) <= 35 * rate for chunk in chunks))
        self.assertEqual(len(chunks[0]), 30 * rate)
        self.assertEqual(
            transcribe.split_audio_chunks(samples[: 30 * rate]).__len__(), 1
        )

    def test_chunk_transcripts_join_by_language(self):
        self.assertEqual(
            transcribe.join_chunk_transcripts([" hello ", "world "], "en"),
            "hello world",
        )
        self.assertEqual(
            transcribe.join_chunk_transcripts(["你好 ", "世界"], "zh"), "你好世界"
        )
        self.assertEqual(
            transcribe.join_chunk_transcripts(["かな ", "です"], "ja"), "かなです"
        )
        self.assertEqual(
            transcribe.join_chunk_transcripts(["你好 ", "世界"], None), "你好世界"
        )
        self.assertEqual(
            transcribe.join_chunk_transcripts(["", "  ", " hi "], "en"), "hi"
        )

    def test_multipart_parsing_keeps_fields_and_files(self):
        content_type, body = multipart(
            {"model": "m", "language": "en"},
            {"file": ("speech.wav", "audio/wav", b"RIFFdata")},
        )
        fields, files = transcribe.parse_multipart(content_type, body)
        self.assertEqual(fields, {"model": ["m"], "language": ["en"]})
        self.assertEqual(files["file"], ("speech.wav", "audio/wav", b"RIFFdata"))

    def test_parse_multipart_refuses_other_content_types(self):
        with self.assertRaises(APIError) as caught:
            transcribe.parse_multipart("application/json", b"{}")
        self.assertEqual(caught.exception.status, 415)


class FakeBackend:
    def __init__(self):
        self.calls = []
        self.alignment_calls = []

    pid = 4242

    def alive(self):
        return True

    def transcribe(
        self,
        samples,
        language,
        transcript_mode,
        max_new_tokens=0,
        *,
        alignment=False,
        decode=True,
    ):
        self.calls.append((len(samples), language, transcript_mode))
        assert np.isfinite(samples).all()
        self.assert_finite = True
        text = f"{language or 'auto'}/{transcript_mode}/{len(samples)}"
        if not alignment:
            return text
        self.alignment_calls.append((len(samples), language, transcript_mode, decode))
        frames = max(1, int(-(-len(samples) // 160) // 8))
        boundary_frames = max(1, len(samples) // 160)
        row = {
            "frames": frames,
            "classes": 14965,
            "boundary_frames": boundary_frames,
            "log_probs": np.zeros((frames, 14965), dtype=np.float32),
            "boundary_logits": np.zeros((boundary_frames, 2), dtype=np.float32),
        }
        return {"text": "" if not decode else text, "tokens": [1], "alignment": row}

    def close(self):
        pass


class FakeAligner:
    def __init__(self):
        self.calls = []

    def align_chunks(self, texts, rows, language):
        self.calls.append(("chunks", texts, len(rows), language))
        return [("hello", 0.0, 0.5), ("world", 0.5, 1.0)], [], None

    def align_text(self, text, rows, language):
        self.calls.append(("text", text, len(rows), language))
        words = [
            (word, 0.1 * (index + 1), 0.1 * (index + 1) + 0.08)
            for index, word in enumerate(text.split())
        ]
        return words, [], None


class TranscribeHttpTests(unittest.TestCase):
    def start_server(self, backend, api_key=None, aligner=None, allowed_origins=()):
        args = SimpleNamespace(
            model="CohereLabs/cohere-transcribe-2.0",
            served_model_name=[],
            max_request_size=8 * 1024 * 1024,
            api_key=api_key,
            allowed_host=None,
            allowed_origin=None,
            host="127.0.0.1",
            port=0,
        )
        family = SimpleNamespace(name="Cohere-Transcribe-2.0")
        server = transcribe.TranscribeServer(
            ("127.0.0.1", 0),
            args=args,
            backend=backend,
            family=family,
            allowed_hosts={"127.0.0.1", "localhost"},
            allowed_origins=frozenset(allowed_origins),
            aligner=aligner,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port

    def request(self, port, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(connection.close)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.getheader("Content-Type"), response.read()

    def test_unix_socket_is_bound_and_removed_on_close(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as scratch:
            path = Path(scratch) / "asr.sock"
            args = SimpleNamespace(
                model="asr", served_model_name=[], max_request_size=1024, api_key=None
            )
            server = transcribe.TranscribeServer(
                ("unix:" + str(path), 0),
                args=args,
                backend=FakeBackend(),
                family=SimpleNamespace(name="Cohere-Transcribe-2.0"),
                allowed_hosts={"localhost"},
                allowed_origins=frozenset(),
            )
            try:
                self.assertIsNone(server.server_port)
                self.assertTrue(path.is_socket())
            finally:
                server.server_close()
            self.assertFalse(path.exists())

    def test_browser_preflight_admits_only_configured_origins(self):
        origin = "https://transcribe.example"
        port = self.start_server(
            FakeBackend(), api_key="secret", allowed_origins={parse_origin(origin)}
        )
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(connection.close)
        connection.request(
            "OPTIONS",
            "/v1/audio/transcriptions",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization, content-type",
            },
        )
        response = connection.getresponse()
        response.read()
        self.assertEqual(response.status, 204)
        self.assertEqual(response.getheader("Access-Control-Allow-Origin"), origin)
        self.assertIn("POST", response.getheader("Access-Control-Allow-Methods", ""))
        self.assertIn(
            "authorization", response.getheader("Access-Control-Allow-Headers", "")
        )
        status, _, _ = self.request(
            port,
            "OPTIONS",
            "/v1/audio/transcriptions",
            headers={
                "Origin": "https://untrusted.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(status, 403)

    def test_models_health_and_status(self):
        backend = FakeBackend()
        port = self.start_server(backend)
        status, _, body = self.request(port, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"status": "ok"})
        status, _, body = self.request(port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        listing = json.loads(body)["data"]
        self.assertEqual(listing[0]["id"], "CohereLabs/cohere-transcribe-2.0")
        self.assertEqual(listing[0]["input_modalities"], ["audio"])
        self.assertFalse(listing[0]["vision"])
        status, _, body = self.request(
            port, "GET", "/v1/models/CohereLabs/cohere-transcribe-2.0"
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["id"], "CohereLabs/cohere-transcribe-2.0")
        status, _, _ = self.request(port, "GET", "/v1/models/other/model")
        self.assertEqual(status, 404)
        status, _, body = self.request(port, "GET", "/status")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["mode"], "transcription")

    def test_transcription_json_text_and_verbose_formats(self):
        backend = FakeBackend()
        port = self.start_server(backend)
        samples = np.zeros(320, dtype=np.float32)
        content_type, body = multipart(
            {"model": "CohereLabs/cohere-transcribe-2.0", "language": "en"},
            {"file": ("clip.wav", "audio/wav", pcm16_wav(samples))},
        )
        with mock.patch.object(diagnostics, "print_status"):
            status, response_type, response = self.request(
                port,
                "POST",
                "/v1/audio/transcriptions",
                body=body,
                headers={"Content-Type": content_type},
            )
        self.assertEqual(status, 200, response)
        self.assertEqual(response_type, "application/json")
        self.assertEqual(json.loads(response), {"text": "en/verbatim/320"})
        self.assertEqual(backend.calls, [(320, "en", "verbatim")])
        self.assertTrue(backend.assert_finite)

        content_type, body = multipart(
            {"response_format": "text", "transcript_mode": "clean"},
            {"file": ("clip.wav", "audio/wav", pcm16_wav(samples))},
        )
        with mock.patch.object(diagnostics, "print_status"):
            status, response_type, response = self.request(
                port,
                "POST",
                "/v1/audio/transcriptions",
                body=body,
                headers={"Content-Type": content_type},
            )
        self.assertEqual(status, 200)
        self.assertTrue(response_type.startswith("text/plain"))
        self.assertEqual(response, b"auto/clean/320")
        self.assertEqual(backend.calls[-1], (320, None, "clean"))

        content_type, body = multipart(
            {"language": "zh", "response_format": "verbose_json"},
            {"file": ("clip.wav", "audio/wav", pcm16_wav(samples))},
        )
        with mock.patch.object(diagnostics, "print_status"):
            status, _, response = self.request(
                port,
                "POST",
                "/v1/audio/transcriptions",
                body=body,
                headers={"Content-Type": content_type},
            )
        self.assertEqual(status, 200)
        payload = json.loads(response)
        self.assertEqual(payload["task"], "transcribe")
        self.assertEqual(payload["language"], "zh")
        self.assertEqual(payload["text"], "zh/verbatim/320")
        self.assertAlmostEqual(payload["duration"], 0.02)

    def test_transcription_request_errors(self):
        backend = FakeBackend()
        port = self.start_server(backend)
        samples = pcm16_wav(np.zeros(320, dtype=np.float32))
        cases = [
            ("language", "xx", 400),
            ("transcript_mode", "other", 400),
            ("response_format", "invalid", 400),
            ("temperature", "0.5", 400),
            ("model", "other/model", 404),
            ("timestamp_granularities[]", "character", 400),
        ]
        for field, value, expected in cases:
            with self.subTest(field=field):
                fields = {field: value}
                if field != "language":
                    fields["language"] = "en"
                content_type, body = multipart(
                    fields,
                    {"file": ("clip.wav", "audio/wav", samples)},
                )
                status, _, response = self.request(
                    port,
                    "POST",
                    "/v1/audio/transcriptions",
                    body=body,
                    headers={"Content-Type": content_type},
                )
                self.assertEqual(status, expected, response)
                self.assertIn("error", json.loads(response))
        content_type, body = multipart({}, {})
        status, _, _ = self.request(
            port,
            "POST",
            "/v1/audio/transcriptions",
            body=body,
            headers={"Content-Type": content_type},
        )
        self.assertEqual(status, 400)
        status, _, _ = self.request(
            port,
            "POST",
            "/v1/audio/transcriptions",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 415)
        self.assertEqual(backend.calls, [])

    def _post_fields(self, port, fields, samples):
        content_type, body = multipart(
            fields, {"file": ("clip.wav", "audio/wav", pcm16_wav(samples))}
        )
        with mock.patch.object(diagnostics, "print_status"):
            return self.request(
                port,
                "POST",
                "/v1/audio/transcriptions",
                body=body,
                headers={"Content-Type": content_type},
            )

    def test_verbose_json_word_and_segment_timestamps(self):
        backend = FakeBackend()
        aligner = FakeAligner()
        port = self.start_server(backend, aligner=aligner)
        samples = np.zeros(320, dtype=np.float32)
        status, _, response = self._post_fields(
            port,
            {
                "language": "en",
                "response_format": "verbose_json",
                "timestamp_granularities[]": "word",
            },
            samples,
        )
        self.assertEqual(status, 200, response)
        payload = json.loads(response)
        self.assertEqual(
            payload["words"],
            [
                {"word": "hello", "start": 0.0, "end": 0.5},
                {"word": "world", "start": 0.5, "end": 1.0},
            ],
        )
        self.assertEqual(
            payload["segments"],
            [{"id": 0, "start": 0.0, "end": 1.0, "text": "hello world"}],
        )
        self.assertEqual(backend.alignment_calls, [(320, "en", "verbatim", True)])
        self.assertEqual(aligner.calls[-1][0], "chunks")

        status, _, response = self._post_fields(
            port,
            {
                "language": "en",
                "response_format": "verbose_json",
                "timestamp_granularities": "word,segment",
            },
            samples,
        )
        self.assertEqual(status, 200, response)
        payload = json.loads(response)
        self.assertIn("words", payload)
        self.assertEqual(
            payload["segments"],
            [{"id": 0, "start": 0.0, "end": 1.0, "text": "hello world"}],
        )

    def test_srt_and_vtt_response_formats(self):
        backend = FakeBackend()
        aligner = FakeAligner()
        port = self.start_server(backend, aligner=aligner)
        samples = np.zeros(320, dtype=np.float32)
        status, response_type, response = self._post_fields(
            port, {"language": "en", "response_format": "srt"}, samples
        )
        self.assertEqual(status, 200, response)
        self.assertEqual(response_type, "application/x-subrip; charset=utf-8")
        self.assertEqual(
            response,
            b"1\n00:00:00,000 --> 00:00:01,000\nhello world\n",
        )
        status, response_type, response = self._post_fields(
            port, {"language": "en", "response_format": "vtt"}, samples
        )
        self.assertEqual(status, 200, response)
        self.assertEqual(response_type, "text/vtt; charset=utf-8")
        self.assertTrue(response.startswith(b"WEBVTT\n\n"))
        self.assertIn(b"00:00:00.000 --> 00:00:01.000\nhello world", response)

    def test_forced_alignment_text_skips_the_decoder(self):
        backend = FakeBackend()
        aligner = FakeAligner()
        port = self.start_server(backend, aligner=aligner)
        samples = np.zeros(320, dtype=np.float32)
        status, _, response = self._post_fields(
            port,
            {
                "language": "en",
                "response_format": "verbose_json",
                "timestamp_granularities[]": "word",
                "text": "  hello world  ",
            },
            samples,
        )
        self.assertEqual(status, 200, response)
        payload = json.loads(response)
        self.assertEqual(payload["text"], "hello world")
        self.assertEqual(
            payload["words"],
            [
                {"word": "hello", "start": 0.1, "end": 0.18},
                {"word": "world", "start": 0.2, "end": 0.28},
            ],
        )
        self.assertEqual(backend.alignment_calls, [(320, "en", "verbatim", False)])
        self.assertEqual(aligner.calls[-1][:2], ("text", "hello world"))

    def test_alignment_without_installed_aligner_is_unavailable(self):
        backend = FakeBackend()
        port = self.start_server(backend)
        status, _, response = self._post_fields(
            port,
            {"language": "en", "timestamp_granularities[]": "word"},
            np.zeros(320, dtype=np.float32),
        )
        self.assertEqual(status, 503, response)

    def test_api_key_and_host_validation(self):
        backend = FakeBackend()
        port = self.start_server(backend, api_key="secret")
        status, _, _ = self.request(port, "GET", "/health")
        self.assertEqual(status, 200)
        status, _, _ = self.request(port, "GET", "/v1/models")
        self.assertEqual(status, 401)
        status, _, _ = self.request(
            port, "GET", "/v1/models", headers={"Authorization": "Bearer secret"}
        )
        self.assertEqual(status, 200)
        status, _, _ = self.request(
            port, "GET", "/health", headers={"Host": "evil.example"}
        )
        self.assertEqual(status, 403)


if __name__ == "__main__":
    unittest.main()


class AlignmentHelperTests(unittest.TestCase):
    def test_forced_alignment_chooses_a_winning_transition_when_two_tie(self):
        from server import alignment

        logits = np.array(
            [
                [-2, -2, -1],
                [-1, -1, -2],
                [-2, -2, -2],
                [0, -1, -1],
            ],
            dtype=np.float32,
        )
        path = alignment._forced_align(logits, [1, 2], 0)
        self.assertEqual(float(logits[np.arange(4), path].sum()), -5.0)
        self.assertEqual(
            [token for token, _ in itertools.groupby(path) if token], [1, 2]
        )

    def test_forced_alignment_path_and_merge(self):
        from server import alignment

        # A two-label target over five frames: the best path holds the first
        # label over the first two frames, a blank, then the second label.
        log_probs = np.full((5, 3), -10.0, dtype=np.float32)
        for frame, code in enumerate((0, 0, 2, 1, 1)):
            log_probs[frame, code] = 0.0
        path = alignment._forced_align(log_probs, [0, 1], 2)
        self.assertEqual(path.tolist(), [0, 0, 2, 1, 1])
        self.assertEqual(alignment._merge_spans(path, 2), [(0, 2), (3, 5)])
        # Equal scores break ties toward staying in the current state, as
        # torchaudio does.
        ties = np.zeros((5, 3), dtype=np.float32)
        self.assertEqual(
            alignment._forced_align(ties, [1, 1], 2).tolist(),
            [1, 2, 1, 1, 1],
        )

    def test_place_word_boundaries_keeps_windows_order_and_duration(self):
        from server import alignment

        start = np.zeros(40, dtype=np.float64)
        end = np.zeros(40, dtype=np.float64)
        start[10] = 2.0
        end[20] = 2.0
        start[24] = 1.0
        end[31] = 1.0
        boundaries = alignment._place_word_boundaries(
            start,
            end,
            [(10, 20), (24, 31)],
            window=8,
            penalty=0.05,
            min_duration=6,
        )
        self.assertIsNotNone(boundaries)
        (s1, e1), (s2, e2) = boundaries
        self.assertLess(s1, e1)
        self.assertLessEqual(e1, s2)
        self.assertLess(s2, e2)
        self.assertGreaterEqual(e1 - s1, 6)
        self.assertGreaterEqual(e2 - s2, 6)
        self.assertTrue(abs(s1 - 10) <= 8 and abs(e2 - 31) <= 8)
        self.assertEqual(
            alignment._place_word_boundaries(
                start, end, [], window=8, penalty=0.05, min_duration=6
            ),
            [],
        )

    def test_subtitle_cues_and_formatting(self):
        from server import alignment

        words = [
            ("Hello", 0.0, 0.4),
            ("world,", 0.4, 0.9),
            ("this", 1.8, 2.1),
            ("is", 2.1, 2.3),
            ("a", 2.3, 2.4),
            ("test.", 2.4, 3.0),
        ]
        segments = alignment.words_to_segments(words, "en")
        self.assertEqual(
            [segment["text"] for segment in segments],
            ["Hello world,", "this is a test."],
        )
        self.assertEqual(segments[0]["start"], 0.0)
        self.assertEqual(segments[0]["end"], 0.9)
        srt = alignment.format_srt(segments)
        self.assertIn("1\n00:00:00,000 --> 00:00:00,900\nHello world,\n", srt)
        self.assertIn("2\n00:00:01,800 --> 00:00:03,000\nthis is a test.\n", srt)
        vtt = alignment.format_vtt(segments)
        self.assertTrue(vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:00.900\n"))
        cjk = alignment.words_to_segments([("你", 0.0, 0.2), ("好", 0.2, 0.5)], "zh")
        self.assertEqual(cjk[0]["text"], "你好")
        wrapped = alignment._wrap_cue_text(
            "one two three four five six seven eight nine ten", 12
        )
        self.assertTrue(all(len(line) <= 12 for line in wrapped.splitlines()))


class EngineClientProtocolTests(unittest.TestCase):
    def test_alignment_frame_is_read_after_the_json(self):
        import sys
        import tempfile

        script = f"""#!{sys.executable}
import json, struct, sys
def write_frame(payload):
    sys.stdout.buffer.write(struct.pack("<I", len(payload)) + payload)
    sys.stdout.buffer.flush()
def read_exact(count):
    data = b""
    while len(data) < count:
        part = sys.stdin.buffer.read(count - len(data))
        if not part:
            raise SystemExit(0)
        data += part
    return data
write_frame(b'{{"ready":true}}')
while True:
    head = sys.stdin.buffer.read(8)
    if len(head) < 8:
        break
    json_len, samples = struct.unpack("<II", head)
    options = json.loads(read_exact(json_len))
    read_exact(samples * 4)
    if not options.get("alignment"):
        write_frame(json.dumps({{"text":"plain","tokens":[1]}}).encode())
        continue
    assert options.get("decode") is False
    write_frame(json.dumps({{"text":"","tokens":[],"alignment":{{"frames":2,"classes":3,"boundary_frames":4}}}}).encode())
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    payload = struct.pack("<" + "f" * len(values), *values)
    sys.stdout.buffer.write(struct.pack("<I", len(payload)) + payload)
    sys.stdout.buffer.flush()
"""
        with tempfile.TemporaryDirectory() as scratch:
            binary = Path(scratch) / "fake-asr"
            binary.write_text(script)
            binary.chmod(0o755)
            client = transcribe.EngineClient(binary, scratch)
            try:
                samples = np.zeros(32, dtype=np.float32)
                self.assertEqual(client.transcribe(samples, "en", "verbatim"), "plain")
                result = client.transcribe(
                    samples, "en", "verbatim", alignment=True, decode=False
                )
                self.assertEqual(result["text"], "")
                row = result["alignment"]
                self.assertEqual(row["log_probs"].shape, (2, 3))
                self.assertEqual(row["boundary_logits"].shape, (4, 2))
                np.testing.assert_allclose(
                    row["log_probs"], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
                )
                np.testing.assert_allclose(row["boundary_logits"][0], [10.0, 20.0])
            finally:
                client.close()
            self.assertTrue(client._process.stdout.closed)
