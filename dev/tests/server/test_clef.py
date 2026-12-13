import base64
import http.client
import io
import json
import threading
import time
import unittest

from server import clef, clef_images
from server import server as api

MODEL = "Cloudflare/clef-2"
API_KEY = "test-key"


def png_bytes(color=(200, 30, 30)):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buffer, format="PNG")
    return buffer.getvalue()


def png_data_url(color=(200, 30, 30)):
    return "data:image/png;base64," + base64.b64encode(png_bytes(color)).decode()


def run_native_worker(record):
    import socket

    class FakeTokenizer:
        def tokenize_segment(self, text, *, allow_special=False):
            return [ord(ch) % 200 for ch in text[:4]] or [1]

    class FakeProcess:
        def poll(self):
            return None

        def terminate(self):
            pass

    client, server_sock = socket.socketpair()
    captured = {}
    try:
        with client.makefile("rb") as replies:
            worker = clef.NativeClefWorker(
                FakeProcess(), client, replies, FakeTokenizer()
            )

            def responder():
                data = b""
                try:
                    while b"\n" not in data:
                        chunk = server_sock.recv(65536)
                        if not chunk:
                            return
                        data += chunk
                except OSError:
                    return
                captured["req"] = json.loads(data)
                rows = [
                    [0.001, 0.999] if len(spec["labels"]) == 2 else [1.0]
                    for _, spec in record["specs"]
                ]
                server_sock.sendall(
                    json.dumps(
                        {"probabilities": rows, "tokens": len(captured["req"]["ids"])}
                    ).encode("utf-8")
                    + b"\n"
                )

            thread = threading.Thread(target=responder, daemon=True)
            thread.start()
            probs, tokens = worker.score(record, time.monotonic() + 30)
            thread.join(timeout=3)
    finally:
        client.close()
        server_sock.close()
    return captured["req"], probs, tokens


class FakeWorker:
    def __init__(self):
        self.calls = []

    def is_ready(self):
        return True

    def score(self, record, deadline):
        self.calls.append((record, deadline))
        probabilities = {
            "availability": [0.8, 0.2],
            "priority": [0.3, 0.7],
        }
        return (
            {qid: probabilities[qid] for qid in record["body"]["questions"]},
            17,
        )


class FakeVisionWorker(FakeWorker):
    vision = True


class ClefTests(unittest.TestCase):
    def setUp(self):
        self.worker = FakeWorker()
        self.server = api.FrontendServer(
            ("127.0.0.1", 0),
            clef.ClefApp(self.worker),
            api_key=API_KEY,
            webui=False,
        )
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        if headers is None:
            headers = {"Content-Type": "application/json"} if body is not None else {}
        payload = json.dumps(body) if isinstance(body, (dict, list)) else body
        connection.request(method, path, payload, headers)
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        return response.status, json.loads(payload)

    def systemone_body(self, **overrides):
        body = {
            "model": MODEL,
            "state": {"summary": "The package is in stock and ships today."},
            "questions": {
                "availability": {
                    "type": "choice",
                    "criteria": {
                        "zebra": "The package is available.",
                        "ant": "The package is unavailable.",
                    },
                },
                "priority": {
                    "type": "choice",
                    "criteria": {
                        "routine": "The request can wait.",
                        "urgent": "The request needs immediate action.",
                    },
                },
            },
        }
        body.update(overrides)
        return body

    def use_vision_worker(self):
        worker = FakeVisionWorker()
        self.server.app = clef.ClefApp(worker)
        return worker

    @property
    def authorized_headers(self):
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        }

    def test_systemone_scores_multiple_questions_in_one_worker_call(self):
        body = self.systemone_body()
        started = time.monotonic()

        status, response = self.request(
            "POST", "/v1/systemone", body, self.authorized_headers
        )

        self.assertEqual(status, 200, response)
        self.assertEqual(
            list(response["answers"]["availability"]["probabilities"].items()),
            [("zebra", 0.8), ("ant", 0.2)],
        )
        self.assertEqual(
            list(response["answers"]["priority"]["probabilities"].items()),
            [("routine", 0.3), ("urgent", 0.7)],
        )
        self.assertEqual(response["usage"], {"input_tokens": 17, "output_tokens": 0})
        self.assertEqual(len(self.worker.calls), 1)
        record, deadline = self.worker.calls[0]
        self.assertEqual(record["body"], body)
        self.assertIsInstance(deadline, float)
        self.assertGreater(deadline, started)
        self.assertLess(deadline, time.monotonic() + 3600)

    def test_systemone_requires_api_key(self):
        status, response = self.request("POST", "/v1/systemone", self.systemone_body())

        self.assertEqual(status, 401, response)
        self.assertEqual(self.worker.calls, [])

    def test_chat_completions_is_not_served(self):
        status, response = self.request(
            "POST",
            "/v1/chat/completions",
            {"model": MODEL, "messages": []},
            self.authorized_headers,
        )

        self.assertEqual(status, 404, response)
        self.assertEqual(self.worker.calls, [])

    def test_systemone_rejects_malformed_questions(self):
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(
                questions={"availability": {"type": "choice", "criteria": []}}
            ),
            self.authorized_headers,
        )

        self.assertEqual(status, 422, response)
        self.assertEqual(self.worker.calls, [])

    def test_systemone_rejects_unsupported_media(self):
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(images=[{"type": "image_url"}]),
            self.authorized_headers,
        )

        self.assertEqual(status, 422, response)
        self.assertEqual(self.worker.calls, [])

    def test_systemone_rejects_valid_images_on_text_only_worker(self):
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(images=[png_data_url()]),
            self.authorized_headers,
        )

        self.assertEqual(status, 422, response)
        self.assertEqual(self.worker.calls, [])

    def test_systemone_accepts_image_on_vision_worker(self):
        worker = self.use_vision_worker()
        body = self.systemone_body(images=[png_data_url()])

        status, response = self.request(
            "POST", "/v1/systemone", body, self.authorized_headers
        )

        self.assertEqual(status, 200, response)
        self.assertEqual(len(worker.calls), 1)
        record, _ = worker.calls[0]
        self.assertEqual(record["body"], body)
        self.assertEqual(len(record["images"]), 1)
        image = record["images"][0]
        self.assertEqual((image.grid_height, image.grid_width), (16, 16))
        self.assertEqual(image.tokens, 64)
        self.assertEqual(len(image.pixels), 256 * 256 * 3)
        self.assertEqual(image.pixels[:3], bytes((200, 30, 30)))

    def test_systemone_accepts_subq_image_object(self):
        worker = self.use_vision_worker()
        image = {
            "mediaType": "image/png",
            "base64": base64.b64encode(png_bytes()).decode(),
        }
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(images=[image]),
            self.authorized_headers,
        )

        self.assertEqual(status, 200, response)
        self.assertEqual(len(worker.calls[0][0]["images"]), 1)

    def test_systemone_rejects_malformed_image_on_vision_worker(self):
        worker = self.use_vision_worker()
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(images=[{"type": "image_url"}]),
            self.authorized_headers,
        )

        self.assertEqual(status, 422, response)
        self.assertEqual(response["detail"][0]["loc"], ["body", "images", 0])
        self.assertEqual(worker.calls, [])

    def test_systemone_rejects_excess_images_on_vision_worker(self):
        worker = self.use_vision_worker()
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(images=[png_data_url()] * 65),
            self.authorized_headers,
        )

        self.assertEqual(status, 422, response)
        self.assertEqual(worker.calls, [])

    def test_systemone_rejects_video_on_vision_worker(self):
        worker = self.use_vision_worker()
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(videos=[{"type": "video_url", "url": png_data_url()}]),
            self.authorized_headers,
        )

        self.assertEqual(status, 422, response)
        self.assertEqual(worker.calls, [])

    def test_systemone_rejects_another_model(self):
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(model="other/model"),
            self.authorized_headers,
        )

        self.assertEqual(status, 404, response)
        self.assertEqual(self.worker.calls, [])

    def test_models_advertise_clef_2(self):
        status, response = self.request(
            "GET", "/v1/models", headers=self.authorized_headers
        )

        self.assertEqual(status, 200, response)
        self.assertIn(MODEL, [model["id"] for model in response["data"]])
        model = next(m for m in response["data"] if m["id"] == MODEL)
        self.assertFalse(model["vision"])
        self.assertEqual(model["input_modalities"], ["text"])
        self.assertEqual(model["limits"]["images"], 0)

    def test_models_advertise_vision_for_vision_worker(self):
        self.use_vision_worker()
        status, response = self.request(
            "GET", "/v1/models", headers=self.authorized_headers
        )

        self.assertEqual(status, 200, response)
        model = next(m for m in response["data"] if m["id"] == MODEL)
        self.assertTrue(model["vision"])
        self.assertEqual(model["input_modalities"], ["text", "image"])
        self.assertEqual(model["limits"]["images"], 64)


class ClefNativeEncoderTests(unittest.TestCase):
    def test_bpe_encode_matches_merges_and_specials(self):
        from server import clef_encode

        ranks = {bytes([b]): b for b in range(256)}
        ranks[b"ab"] = 256
        ranks[b"abc"] = 257
        self.assertEqual(clef_encode._bpe_encode(b"abc", ranks), [257])
        self.assertEqual(clef_encode._bpe_encode(b"abx", ranks), [256, ord("x")])

    def test_native_worker_protocol_maps_sorted_options_back(self):
        import json
        import socket

        from server import clef

        class FakeTokenizer:
            def tokenize_segment(self, text, *, allow_special=False):
                return [ord(ch) % 200 for ch in text[:4]] or [1]

        class FakeProcess:
            def poll(self):
                return None

            def terminate(self):
                pass

        client, server_sock = socket.socketpair()
        try:
            with client.makefile("rb") as replies:
                worker = clef.NativeClefWorker(
                    FakeProcess(), client, replies, FakeTokenizer()
                )
                body = {
                    "state": "Paris is in France.",
                    "questions": {
                        "country": {
                            "type": "choice",
                            "instructions": "Which country?",
                            "criteria": {"fr": "France", "de": "Germany"},
                        }
                    },
                }
                specs = [
                    (
                        "country",
                        {
                            "kind": "choice",
                            "instructions": "Which country?",
                            "labels": ("fr", "de"),
                            "descriptions": ("France", "Germany"),
                        },
                    )
                ]
                import threading

                captured = {}

                def responder():
                    line = server_sock.recv(65536).decode("utf-8")
                    captured["req"] = json.loads(line)
                    server_sock.sendall(
                        json.dumps(
                            {
                                "probabilities": [[0.001, 0.999]],
                                "tokens": len(captured["req"]["ids"]),
                            }
                        ).encode("utf-8")
                        + b"\n"
                    )

                t = threading.Thread(target=responder)
                t.start()
                probs, tokens = worker.score(
                    {"body": body, "specs": specs}, time.monotonic() + 30
                )
                t.join()
                self.assertNotIn("images", captured["req"])
                self.assertEqual(captured["req"]["counts"], [2])
                self.assertEqual(captured["req"]["types"], [1])
                self.assertEqual(tokens, len(captured["req"]["ids"]))
                self.assertAlmostEqual(probs["country"][0], 0.999, places=6)
                self.assertAlmostEqual(probs["country"][1], 0.001, places=6)
        finally:
            client.close()
            server_sock.close()

    def _country_record(self, body_images=None):
        body = {
            "state": "Paris is in France.",
            "questions": {
                "country": {
                    "type": "choice",
                    "instructions": "Which country?",
                    "criteria": {"fr": "France", "de": "Germany"},
                }
            },
        }
        if body_images is not None:
            body["images"] = body_images
        specs = [
            (
                "country",
                {
                    "kind": "choice",
                    "instructions": "Which country?",
                    "labels": ("fr", "de"),
                    "descriptions": ("France", "Germany"),
                },
            )
        ]
        return {"body": body, "specs": specs}

    def test_native_worker_sends_prepared_images_on_the_wire(self):
        from types import SimpleNamespace

        stub = SimpleNamespace(
            grid_height=4, grid_width=6, tokens=12, pixels=bytes(range(12))
        )
        record = {**self._country_record(), "images": [stub]}

        req, probs, _ = run_native_worker(record)

        self.assertEqual(
            req["images"],
            [
                {
                    "start": req["ids"].index(248056),
                    "grid_height": 4,
                    "grid_width": 6,
                    "pixels": base64.b64encode(stub.pixels).decode("ascii"),
                }
            ],
        )
        start = req["images"][0]["start"]
        self.assertEqual(req["ids"][start - 1], 248053)
        self.assertEqual(req["ids"][start : start + 12], [248056] * 12)
        self.assertEqual(req["ids"][start + 12], 248054)
        self.assertAlmostEqual(probs["country"][0], 0.999, places=6)

    def test_native_worker_prepares_body_images_itself(self):
        record = self._country_record(body_images=[png_data_url()])

        req, _, _ = run_native_worker(record)

        self.assertEqual(len(req["images"]), 1)
        wire = req["images"][0]
        self.assertEqual((wire["grid_height"], wire["grid_width"]), (16, 16))
        pixels = base64.b64decode(wire["pixels"], validate=True)
        self.assertEqual(len(pixels), 256 * 256 * 3)
        self.assertEqual(pixels[:3], bytes((200, 30, 30)))
        start = wire["start"]
        self.assertEqual(req["ids"][start - 1], 248053)
        self.assertEqual(req["ids"][start : start + 64], [248056] * 64)
        self.assertEqual(req["ids"][start + 64], 248054)

    def test_native_worker_rejects_malformed_body_images(self):
        from server.errors import APIError

        record = self._country_record(body_images=[{"type": "image_url"}])
        with self.assertRaises(APIError) as caught:
            run_native_worker(record)
        self.assertEqual(caught.exception.status, 400)

    def test_portable_worker_rejects_images(self):
        from server.errors import APIError

        worker = clef.ClefWorker(None, None, None)
        with self.assertRaises(APIError) as caught:
            worker.score(
                {"body": {"images": [png_data_url()]}, "specs": []},
                time.monotonic() + 30,
            )
        self.assertEqual(caught.exception.status, 400)


class ClefImageInputTests(unittest.TestCase):
    def test_supported_shapes_prepare_the_same_pixels(self):
        url = png_data_url()
        shapes = [
            url,
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "image_url", "image_url": url},
            {"url": url},
            {
                "mediaType": "image/png",
                "base64": base64.b64encode(png_bytes()).decode(),
            },
        ]
        prepared = [clef_images.prepare_clef_images([shape])[0] for shape in shapes]

        for image in prepared:
            self.assertEqual(image.tokens, prepared[0].tokens)
            self.assertEqual(image.pixels, prepared[0].pixels)
            self.assertEqual((image.grid_height, image.grid_width), (16, 16))

    def test_malformed_and_excess_images_are_rejected(self):
        url = png_data_url()
        encoded = base64.b64encode(png_bytes()).decode()
        not_image = (
            "data:image/png;base64," + base64.b64encode(b"not an image").decode()
        )
        cases = [
            ("nope", None),
            ([{"type": "image_url"}], 0),
            ([123], 0),
            (["https://example.com/a.png"], 0),
            ([{"mediaType": "text/plain", "base64": encoded}], 0),
            ([{"mediaType": "image/png", "base64": "!!!"}], 0),
            ([{"mediaType": "image/png", "base64": ""}], 0),
            ([{"type": "video", "url": url}], 0),
            ([not_image], 0),
            ([url, 123], 1),
            ([url] * 65, None),
        ]
        for value, index in cases:
            with self.subTest(value=repr(value)[:60]):
                with self.assertRaises(clef_images.ClefImageError) as caught:
                    clef_images.prepare_clef_images(value)
                self.assertEqual(caught.exception.index, index)

    def test_image_tokens_reaching_the_limit_are_excess(self):
        with self.assertRaises(clef_images.ClefImageError) as caught:
            clef_images.prepare_clef_images([png_data_url()], limit=64)
        self.assertEqual(caught.exception.index, 0)
        prepared = clef_images.prepare_clef_images([png_data_url()], limit=65)
        self.assertEqual(prepared[0].tokens, 64)


class ClefImageEncoderTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace

        self.SimpleNamespace = SimpleNamespace

        class ByteTokenizer:
            def tokenize_segment(self, text, *, allow_special=False):
                return list(text.encode("utf-8"))

        self.tokenizer = ByteTokenizer()
        self.specs = [
            (
                "country",
                SimpleNamespace(
                    kind="choice",
                    instructions="Which country?",
                    labels=("fr", "de"),
                    descriptions=("France", "Germany"),
                ),
            )
        ]
        self.body = {
            "state": "Look at the picture.",
            "questions": {"country": {"type": "choice"}},
        }

    def encode(self, images=(), limit=16384):
        from server.clef_encode import encode_clef_record

        return encode_clef_record(
            self.tokenizer, self.body, self.specs, limit, images=images
        )

    def stub(self, tokens=12):
        return self.SimpleNamespace(
            grid_height=4,
            grid_width=6,
            tokens=tokens,
            pixels=bytes((i % 256 for i in range(tokens))),
        )

    def test_text_only_encoding_has_no_images_key(self):
        encoded = self.encode()
        self.assertNotIn("images", encoded)
        self.assertEqual(encoded["ids"], self.encode(images=())["ids"])

    def test_image_tokens_and_wire_entry(self):
        image = self.stub()
        encoded = self.encode(images=[image])

        self.assertEqual(len(encoded["images"]), 1)
        wire = encoded["images"][0]
        start = wire["start"]
        self.assertEqual(encoded["ids"][start], 248056)
        self.assertEqual(encoded["ids"][start - 1], 248053)
        self.assertEqual(encoded["ids"][start + 12], 248054)
        self.assertEqual((wire["grid_height"], wire["grid_width"]), (4, 6))
        self.assertEqual(base64.b64decode(wire["pixels"]), image.pixels)
        self.assertLess(start + 12, encoded["questions"][0][0])

    def test_spans_shift_past_images_unchanged(self):
        text = self.encode()
        imaged = self.encode(images=[self.stub(12), self.stub(5)])
        shift = 12 + 2 + 5 + 2

        for key in ("questions", "options"):
            for plain, with_images in zip(text[key], imaged[key]):
                self.assertEqual([plain[0] + shift, plain[1] + shift], with_images)
                self.assertEqual(
                    imaged["ids"][with_images[0] : with_images[1]],
                    text["ids"][plain[0] : plain[1]],
                )
        starts = [wire["start"] for wire in imaged["images"]]
        self.assertEqual(starts, sorted(starts))
        for wire, tokens in zip(imaged["images"], (12, 5)):
            segment = imaged["ids"][wire["start"] - 1 : wire["start"] + tokens + 1]
            self.assertEqual(segment, [248053] + [248056] * tokens + [248054])

    def test_images_count_against_the_token_limit(self):
        limit = len(self.encode()["ids"])
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.encode(images=[self.stub()], limit=limit)

    def test_real_prepared_image(self):
        from server import images

        image = images.prepare(png_bytes())
        encoded = self.encode(images=[image])
        wire = encoded["images"][0]
        self.assertEqual((wire["grid_height"], wire["grid_width"]), (16, 16))
        self.assertEqual(base64.b64decode(wire["pixels"]), image.pixels)
        self.assertEqual(
            encoded["ids"][wire["start"] : wire["start"] + image.tokens],
            [248056] * image.tokens,
        )
