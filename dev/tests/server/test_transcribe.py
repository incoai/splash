"""Cohere Transcribe 2's transcription frontend: WAV and converted audio
decoding, long-audio chunking and joining, multipart parsing, and the HTTP
endpoint with an in-process fake engine backend (no model weights)."""

import http.client
import io
import json
import struct
import threading
import unittest
import wave
from types import SimpleNamespace
from unittest import mock

import numpy as np

from server import diagnostics, transcribe
from server.errors import APIError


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

    pid = 4242

    def alive(self):
        return True

    def transcribe(self, samples, language, transcript_mode, max_new_tokens=0):
        self.calls.append((len(samples), language, transcript_mode))
        assert np.isfinite(samples).all()
        self.assert_finite = True
        return f"{language or 'auto'}/{transcript_mode}/{len(samples)}"

    def close(self):
        pass


class TranscribeHttpTests(unittest.TestCase):
    def start_server(self, backend, api_key=None):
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
            allowed_origins=frozenset(),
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
            ("response_format", "srt", 400),
            ("temperature", "0.5", 400),
            ("model", "other/model", 404),
            ("timestamp_granularities[]", "word", 400),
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
