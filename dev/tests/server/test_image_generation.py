"""An image model's server (server/image_generation.py) over the fake image
engine (dev/tests/fake_image_engine.py): the request rules, the synchronous
route and its PNG, the queue, cancelling on disconnect, the other routes,
the engine's start, and `python -m server.image_generation`."""

import base64
import contextlib
import io
import json
import signal
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx
import openai
from PIL import Image

from dev.tests import image_peer, native_peer, video_peer
from dev.tests.server import test_videos
from dev.tests.server_fixtures import console_written, main_args
from server import image_generation as images
from server import image_protocol as wire
from server import protocol, videos
from server import server as api

ENGINE = Path(__file__).resolve().parents[1] / "fake_image_engine.py"
VIDEO_ENGINE = test_videos.ENGINE
MODEL = "MiniMaxAI/MiniMax-H3-Image"
tokenize = test_videos.tokenize
# The fake engine's pixel of seed 7.
SEVEN = bytes((7, 0, 0))
# ImageEngine.run's request: an ImageRequestFrame's fields but its id.
CANVAS = ("image-int8-6", 64, 32, 0, 7, (5, 6, 7))


def output(request_id, width=64, height=32):
    return wire.ImageOutputEvent(request_id, width, height, 7,
                                 wire.ImageOutputFormat.RGB8, SEVEN * width * height)  # fmt: skip


def progress(request_id):
    return videos.wire.VideoProgressEvent(
        request_id, videos.wire.VideoPhase.DENOISE, 1, 6, 1000, 0
    )


def engine(log, step_seconds=0.0, fail=False, hold=False):
    command = [sys.executable, ENGINE, log, str(step_seconds)]
    command += ["fail"] * fail + ["hold"] * hold
    started = images.ImageEngine(command, 30)
    started.start()
    return started


def taken(log):
    """The engine's log: a record per request taken and per cancel."""
    return [json.loads(line) for line in log.read_text().splitlines()]


def decoded(answer):
    """The image of a response: its size and its RGB bytes."""
    picture = Image.open(io.BytesIO(base64.b64decode(answer["data"][0]["b64_json"])))
    return picture.size, picture.mode, picture.tobytes()


class CanvasTest(unittest.TestCase):
    def test_the_canvas_is_the_official_pipelines(self):
        """get_image_canvas_size of diffusers 875373ac: a smaller image is
        generated larger at its aspect, halves round to even."""
        for (width, height, area), canvas in (
            ((1024, 1024, 1024), (1024, 1024)),
            ((1024, 1024, 2048 * 2048), (2048, 2048)),
            ((2048, 2048, 2048 * 2048), (2048, 2048)),
            ((4096, 4096, 2048 * 2048), (4096, 4096)),
            ((4736, 3552, 2048 * 2048), (4736, 3552)),
            ((6272, 2688, 2048 * 2048), (6272, 2688)),
            ((8192, 2432, 2048 * 2048), (8192, 2432)),
            ((9000, 9000, 2048 * 2048), (8992, 8992)),
            # 80 / 32 = 2.5 rounds to 2: Python's round, half to even.
            ((80, 80, 1024), (64, 64)),
            ((112, 112, 1024), (128, 128)),
            ((1, 1, 1024), (32, 32)),
        ):
            with self.subTest(size=(width, height, area)):
                height_, width_ = images.canvas_size(height, width, area)
                self.assertEqual((width_, height_), canvas)

    def test_requests_are_parsed_as_the_route_takes_them(self):
        names = (MODEL,)
        default = images.parse_request({"prompt": "a cat"}, names)
        self.assertEqual(
            (default.size, default.canvas, default.seed, default.steps),
            ("2048x2048", "2048x2048", 0, 0),
        )
        small = images.parse_request({"prompt": "a cat", "size": "1024x512"}, names)
        self.assertEqual((small.size, small.canvas), ("1024x512", "2912x1440"))
        exact = images.parse_request(
            {"prompt": "a cat", "size": "1024x512", "min_generation_area": "1024"},
            names,
        )
        self.assertEqual(exact.canvas, "1024x512")
        # OpenAI's defaults, the steps and the guidance of the DiT: no-ops.
        same = images.parse_request(
            {"prompt": "a cat", "size": "auto", "n": 1, "response_format": "b64_json", "output_format": "png",
             "quality": "auto", "background": "auto", "moderation": "auto", "stream": False,
             "output_compression": 100, "user": "u", "safety_identifier": "s",
             "num_inference_steps": 6, "steps": 6, "guidance_scale": 1.0},
            names,
        )  # fmt: skip
        self.assertEqual((same.steps, same.size), (6, "2048x2048"))

    def test_a_prompts_crlf_becomes_lf(self):
        names = (MODEL,)
        sent, lf = "  一只猫\r\n坐在窗台上\r\n", "  一只猫\n坐在窗台上\n"
        alone = "a cat\ron a roof\n"  # a lone CR stays
        for prompt, parsed in ((sent, lf), (lf, lf), (alone, alone)):
            with self.subTest(prompt=prompt):
                request = images.parse_request({"prompt": prompt}, names)
                self.assertEqual(request.prompt, parsed)


class ImageServerTest(unittest.TestCase):
    def serve(self, step_seconds=0.0, hold=False, fail=False):
        self.log = Path(self.enterContext(tempfile.TemporaryDirectory())) / "log"
        app = images.ImageApp(
            MODEL,
            ("h3-image",),
            engine(self.log, step_seconds, fail=fail, hold=hold),
            tokenize,
        )
        self.addCleanup(app.close)
        server = api.FrontendServer(("127.0.0.1", 0), app)
        server.RequestHandlerClass = images.handler(api.FrontendHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port = server.server_port
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.client = openai.OpenAI(base_url=self.url, api_key="unused", max_retries=0)
        return app

    def post(self, **body):
        return httpx.post(f"{self.url}/images/generations", json=body, timeout=60)

    def test_an_image_is_generated_on_its_canvas_and_returned_as_a_png(self):
        self.serve()
        answer = self.client.images.generate(
            prompt="a cat", model=MODEL, size="64x32",
            extra_body={"seed": 7, "min_generation_area": 1024},
        )  # fmt: skip
        self.assertEqual(answer.output_format, "png")
        payload = answer.model_dump()
        self.assertEqual((payload["size"], payload["canvas"], payload["seed"]),
                         ("64x32", "64x32", 7))  # fmt: skip
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(
            set(payload["phases"]), {"encode", "prepare", "denoise", "decode", "total"}
        )
        self.assertEqual(decoded(payload), ((64, 32), "RGB", SEVEN * 64 * 32))
        self.assertEqual(
            taken(self.log),
            [{"request": 1, "tokens": [97, 32, 99, 97, 116], "dit": "image-int8-6",
              "size": "64x32", "steps": 0, "seed": 7}],
        )  # fmt: skip

    def test_a_smaller_image_is_generated_at_the_area_and_resized(self):
        self.serve()
        answer = self.post(
            prompt="a cat", size="32x64", seed=7, min_generation_area=8192
        )
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(answer.json()["canvas"], "64x128")
        (size, mode, pixels) = decoded(answer.json())
        # A uniform canvas stays uniform through LANCZOS.
        self.assertEqual((size, mode, pixels), ((32, 64), "RGB", SEVEN * 32 * 64))
        self.assertEqual(taken(self.log)[0]["size"], "64x128")
        # The default size and area: 4 MP.
        answer = self.post(prompt="a cat", num_inference_steps=6)
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual((answer.json()["size"], answer.json()["canvas"]),
                         ("2048x2048", "2048x2048"))  # fmt: skip
        self.assertEqual(
            (taken(self.log)[1]["size"], taken(self.log)[1]["steps"]), ("2048x2048", 6)
        )

    def test_an_invalid_request_is_refused_before_the_engine(self):
        self.serve()
        for body, status, code, message in (
            ({"size": "2048"}, 400, "invalid_request_error", "size must be WIDTHxHEIGHT"),
            ({"size": "31x32"}, 400, "invalid_request_error", "each side must be from 32 to 8192"),
            ({"size": "8224x4096"}, 400, "invalid_request_error", "each side"),
            ({"size": "3001x1000"}, 400, "invalid_request_error", "aspect must be from 1:3 to 3:1"),
            ({"size": "4800x4800"}, 400, "invalid_request_error", "is generated on a 4800x4800 canvas"),
            ({"size": "8000x2700"}, 400,
             "invalid_request_error", "a canvas holds at most 20,000,000 pixels"),
            ({"size": "4464x4464"}, 400,
             "invalid_request_error", "the largest square size that fits is 4448x4448"),
            ({"min_generation_area": 1023}, 400, "invalid_request_error",
             "min_generation_area must be an integer in [1024, 16777216]"),
            ({"seed": 2**32}, 400, "invalid_request_error", "seed must be an integer"),
            ({"seed": -1}, 400, "invalid_request_error", "seed must be an integer"),
            ({"seed": True}, 400, "invalid_request_error", "seed must be an integer"),
            ({"prompt": ""}, 400, "invalid_request_error", "prompt must be a non-empty string"),
            ({"model": "other"}, 404, "model_not_found", '"other" is not served'),
            ({"n": 2}, 400, "unsupported_parameter", "n 2"),
            ({"response_format": "url"}, 400, "unsupported_parameter", "response_format"),
            ({"output_format": "jpeg"}, 400, "unsupported_parameter", "output_format"),
            ({"quality": "high"}, 400, "unsupported_parameter", 'quality "high": only "auto"'),
            ({"background": "transparent"}, 400, "unsupported_parameter", "background"),
            ({"stream": True}, 400, "unsupported_parameter", "stream true: only false"),
            ({"output_compression": 50}, 400, "unsupported_parameter", "output_compression"),
            ({"num_inference_steps": 8}, 400, "unsupported_parameter", "num_inference_steps"),
            ({"steps": True}, 400, "unsupported_parameter", "steps"),
            ({"guidance_scale": 4.5}, 400, "unsupported_parameter", "guidance_scale"),
            ({"negative_prompt": "dogs"}, 400, "unsupported_parameter", "negative_prompt"),
            ({"style": "vivid"}, 400, "unsupported_parameter", "style"),
            ({"mask": "m"}, 400, "unsupported_parameter", "mask: MiniMaxAI/MiniMax-H3-Image takes no image inputs yet"),
            ({"image": "i"}, 400, "unsupported_parameter", "image: MiniMaxAI/MiniMax-H3-Image takes no image inputs yet"),
            ({"partial_images": 1}, 400, "unsupported_parameter", "partial_images"),
            ({"seconds": "5"}, 400, "unsupported_parameter", "seconds"),
        ):  # fmt: skip
            with self.subTest(body=body):
                answer = self.post(**({"prompt": "a cat"} | body))
                self.assertEqual(answer.status_code, status)
                error = answer.json()["error"]
                self.assertEqual(error["code"], code)
                self.assertIn(message, error["message"])
        self.assertEqual(taken(self.log), [])

    def test_a_prompt_over_the_text_limit_is_refused(self):
        self.serve()
        answer = self.post(prompt="x" * 4097, size="64x32", min_generation_area=1024)
        self.assertEqual(answer.status_code, 400)
        self.assertIn(
            "the prompt is 4097 tokens; the text encoder takes 1 to 32768, at most "
            "4096 of text",
            answer.json()["error"]["message"],
        )
        answer = self.post(prompt="x" * 4096, size="64x32", min_generation_area=1024)
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(taken(self.log)[0]["tokens"], [ord("x")] * 4096)
        ready = wire.ImageReadyEvent(1, 3, 8192, 0, 20_000_000)
        self.assertEqual(images.prompt_tokens(tokenize, "a", ready), (97,))
        with self.assertRaises(images.APIError):
            images.prompt_tokens(tokenize, "a cat", ready)

    def test_a_canvas_beyond_the_engines_bounds_is_refused(self):
        app = self.serve()
        app.images.engine.ready = wire.ImageReadyEvent(1, 32768, 1024, 0, 1 << 20)
        answer = self.post(prompt="a cat")
        self.assertEqual(answer.status_code, 400)
        self.assertIn("beyond the engine's", answer.json()["error"]["message"])
        self.assertEqual(taken(self.log), [])

    def test_an_engine_failure_is_a_server_error_with_its_message(self):
        self.serve(fail=True)
        answer = self.post(prompt="a cat", size="64x32", min_generation_area=1024)
        self.assertEqual(answer.status_code, 500)
        self.assertEqual(
            answer.json()["error"],
            {"message": "the image VAE failed", "type": "server_error",
             "code": "image_engine_failed"},
        )  # fmt: skip

    def test_the_other_routes(self):
        self.serve()
        listed = httpx.get(f"{self.url}/models").json()["data"]
        self.assertEqual([entry["id"] for entry in listed], [MODEL, "h3-image"])
        self.assertEqual(
            (listed[0]["input_modalities"], listed[0]["output_modalities"]),
            (["text"], ["image"]),
        )
        self.assertEqual(httpx.get(f"{self.url}/models/h3-image").status_code, 200)
        self.assertEqual(httpx.get(f"{self.url}/models/other").status_code, 404)
        base = f"http://127.0.0.1:{self.port}"
        self.assertEqual(httpx.get(f"{base}/health").json(), {"status": "ok"})
        self.assertEqual(httpx.get(f"{base}/ready").json(), {"status": "ready"})
        status = httpx.get(f"{base}/status").json()
        self.assertEqual(status["images"],
                         {"queued": 0, "running": None, "engine": "ready"})  # fmt: skip
        for method, path in (
            ("GET", "/v1/videos"),
            ("POST", "/v1/videos"),
            ("POST", "/v1/chat/completions"),
            ("DELETE", "/v1/images/generations"),
            ("GET", "/v1/images/generations"),
        ):
            with self.subTest(method=method, path=path):
                answer = httpx.request(method, base + path, json={"prompt": "a cat"})
                self.assertEqual(answer.status_code, 404)
                self.assertIn(
                    f"serves the image model {MODEL} at /v1/images/generations; a "
                    "video or language model is served by a server of its own",
                    answer.json()["error"]["message"],
                )
        edits = httpx.post(f"{self.url}/images/edits", json={"prompt": "a cat"})
        self.assertEqual(edits.status_code, 404)
        self.assertIn("does not edit images yet", edits.json()["error"]["message"])
        variations = httpx.post(
            f"{self.url}/images/variations", json={"prompt": "a cat"}
        )
        self.assertEqual(variations.status_code, 404)
        self.assertIn(
            "does not make image variations yet", variations.json()["error"]["message"]
        )
        # The route reads a JSON body alone: a multipart one, as an SDK's file
        # upload sends, is refused.
        form = httpx.post(
            f"{self.url}/images/generations", files={"prompt": (None, "a cat")}
        )
        self.assertEqual(form.status_code, 415)
        self.assertEqual(taken(self.log), [])

    def test_a_chinese_prompt_reaches_the_tokenizer_intact(self):
        self.serve()
        prompt = "一只猫坐在窗台上，傍晚的阳光"
        answer = self.post(prompt=prompt, size="64x32", min_generation_area=1024)
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(taken(self.log)[0]["tokens"], [ord(c) for c in prompt])

    def open_request(self, **body):
        """A POST whose client stays connected until the socket closes."""
        data = json.dumps({"prompt": "a cat", "size": "64x32",
                           "min_generation_area": 1024} | body).encode()  # fmt: skip
        connection = socket.create_connection(("127.0.0.1", self.port))
        connection.sendall(
            b"POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(data)}\r\n\r\n".encode()
            + data
        )
        return connection

    def wait_for(self, predicate, timeout=10):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise AssertionError("timed out")
            time.sleep(0.01)

    def test_a_client_that_disconnects_cancels_its_request_queued_or_running(self):
        app = self.serve(hold=True)
        running = self.open_request(seed=1)
        self.wait_for(lambda: app.images.status()["running"] is not None)
        self.wait_for(lambda: app.images.status()["running"]["phase"] == "denoise")
        self.assertEqual(
            app.images.status()["running"], {"phase": "denoise", "step": 0, "steps": 6}
        )
        queued = self.open_request(seed=2)
        self.wait_for(lambda: app.images.status()["queued"] == 1)
        queued.close()
        self.wait_for(lambda: app.images.status()["queued"] == 0)
        running.close()
        self.wait_for(lambda: app.images.status()["running"] is None)
        answer = self.post(
            prompt="a cat", size="64x32", min_generation_area=1024, seed=3
        )
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(
            [{k: r[k] for k in r if k in ("request", "seed", "cancel")} for r in taken(self.log)],
            [{"request": 1, "seed": 1}, {"cancel": 1}, {"request": 2, "seed": 3}],
        )  # fmt: skip

    def test_the_queue_is_bounded(self):
        app = self.serve(hold=True)
        connections = [self.open_request(seed=0)]
        self.wait_for(lambda: app.images.status()["running"] is not None)
        for seed in range(1, images.MAX_QUEUED_REQUESTS + 1):
            connections.append(self.open_request(seed=seed))
            self.wait_for(lambda n=seed: app.images.status()["queued"] == n)
        answer = self.post(prompt="one too many")
        self.assertEqual(answer.status_code, 503)
        self.assertEqual(answer.json()["error"]["code"], "image_queue_full")
        for connection in reversed(connections):
            connection.close()
        self.wait_for(lambda: app.images.status() | {"engine": None}
                      == {"queued": 0, "running": None, "engine": None})  # fmt: skip

    def test_a_closing_server_refuses_its_queued_requests(self):
        app = self.serve(hold=True)
        connection = self.open_request(seed=0)
        self.addCleanup(connection.close)
        self.wait_for(lambda: app.images.status()["running"] is not None)
        answers = []
        waiting = threading.Thread(
            target=lambda: answers.append(self.post(prompt="queued", size="64x32"))
        )
        waiting.start()
        self.wait_for(lambda: app.images.status()["queued"] == 1)
        app.close()
        waiting.join(10)
        self.assertEqual(answers[0].status_code, 503)
        self.assertEqual(answers[0].json()["error"]["code"], "server_shutdown")


class StartTest(unittest.TestCase):
    """An image engine's start, and the refusals between the image and the
    video engines and servers."""

    def started(self, *frames):
        sent = b"".join(frames)
        engine = images.ImageEngine(
            [sys.executable, "-c", test_videos.SENDS, sent.hex()], 30
        )
        self.addCleanup(engine.close)
        engine.start()
        return engine

    def test_an_engine_that_refuses_its_start_says_why(self):
        with self.assertRaises(images.ImageStartFailed) as raised:
            self.started(image_peer.serialize_event(test_videos.DEVICE_REFUSAL))
        self.assertIn("Apple10", str(raised.exception))
        with self.assertRaises(images.ImageStartFailed):
            self.started(native_peer.serialize_event(test_videos.DEVICE_REFUSAL))

    def test_a_video_engine_serves_no_image_model(self):
        with self.assertRaisesRegex(images.ImageFailed, "serves no image model"):
            self.started(
                video_peer.serialize_event(videos.wire.VideoReadyEvent(1, 2048))
            )
        log = Path(self.enterContext(tempfile.TemporaryDirectory())) / "log"
        engine = images.ImageEngine([sys.executable, VIDEO_ENGINE, log, "0"], 30)
        self.addCleanup(engine.close)
        with self.assertRaisesRegex(images.ImageFailed, "serves no image model"):
            engine.start()

    def test_a_video_server_refuses_an_image_engine(self):
        log = Path(self.enterContext(tempfile.TemporaryDirectory())) / "log"
        engine = videos.VideoEngine([sys.executable, ENGINE, log, "0"], 30)
        self.addCleanup(engine.close)
        with self.assertRaisesRegex(videos.VideoFailed, "not a video protocol event"):
            engine.start(Path("/models/h3-image"))

    def test_a_language_models_engine_is_refused(self):
        ready = protocol.ReadyEvent(1, 2048, False, 1024, 1, (2,))
        with self.assertRaisesRegex(images.ImageFailed, "serves no image model"):
            self.started(native_peer.serialize_event(ready))

    def test_each_server_serves_its_own_target_format(self):
        for record, image, video in (
            ({"target_format": "h3-image"}, True, False),
            ({"target_format": "h3-video"}, False, True),
            ({"target_format": "gguf"}, False, False),
            (None, False, False),
        ):
            with (
                self.subTest(record=record),
                mock.patch.object(images.assembly, "recorded", return_value=record),
            ):
                self.assertIs(images.serves(Path("m")), image)
                self.assertIs(videos.serves(Path("m")), video)

    def run_on(self, *events):
        """The engine that sends ImageReady and events, and the progress run()
        reported of its requests."""
        ready = wire.ImageReadyEvent(1, 32768, 8192, 0, 20_000_000)
        engine = self.started(*map(image_peer.serialize_event, (ready, *events)))
        reported = []
        return engine, lambda: engine.run(CANVAS, reported.append), reported

    def test_an_image_answers_its_own_request_on_its_canvas(self):
        engine, run, reported = self.run_on(
            output(1),
            protocol.ErrorEvent(protocol.FailureClass.REQUEST_ERROR, 1, False,
                                b"cancelled", b"the request was cancelled"),
            progress(1),
            progress(2),
            output(2),
        )  # fmt: skip
        self.assertEqual(run(), output(1))
        # The cancel of request 1 that reached the engine after its image is
        # skipped, with its progress.
        self.assertEqual(run(), output(2))
        self.assertEqual(reported, [progress(2)])
        self.assertTrue(engine.alive())

    def test_an_image_of_another_request_or_canvas_stops_the_engine(self):
        for events, message in (
            ((output(1, 32, 32),), "request 1, 32x32"),
            ((output(2),), "with an image of request 2, 64x32"),
            ((progress(2),), "an event of request 2 during request 1"),
            (
                (
                    protocol.ErrorEvent(
                        protocol.FailureClass.REQUEST_ERROR,
                        3,
                        False,
                        b"cancelled",
                        b"the request was cancelled",
                    ),
                ),
                "an event of request 3 during request 1",
            ),  # fmt: skip
        ):
            with self.subTest(message=message):
                engine, run, reported = self.run_on(*events)
                with self.assertRaises(images.ImageFailed) as raised:
                    run()
                self.assertEqual(raised.exception.code, "image_engine_failed")
                self.assertIn(message, str(raised.exception))
                self.assertEqual(reported, [])
                self.assertFalse(engine.alive())

    def main(self, start):
        """main() of an image model's assembly, its app started by `start`:
        the serve record each serve_forever found, and the one main() left."""
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"
        seen = []
        with (
            mock.patch.object(
                api, "parse_args", return_value=main_args(serve_record=record)
            ),
            mock.patch.object(api.videos, "serves", return_value=False),
            mock.patch.object(api.image_generation, "serves", return_value=True),
            mock.patch.object(api.assembly, "hold", lambda path: (path, None)),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(
                api.image_generation.ImageApp, "start", side_effect=start
            ),
            mock.patch.object(
                api, "FrontendServer", return_value=mock.Mock(server_port=8000)
            ),
            mock.patch.object(api.signal, "signal"),
            mock.patch.object(api.os, "getpid", return_value=4242),
            mock.patch.object(api, "print_status") as status,
        ):
            server = api.FrontendServer.return_value
            server.serve_forever.side_effect = lambda: seen.append(
                (server.server_activate.called, json.loads(record.read_text()))
            )
            with contextlib.suppress(SystemExit):
                api.main()
        self.lines = [call.args[0] for call in status.call_args_list]
        return seen, json.loads(record.read_text()), server

    def test_an_image_server_says_ready_once_it_answers_and_closes_its_app(self):
        app = mock.Mock()
        seen, _, server = self.main(lambda *_: app)
        self.assertEqual(seen, [(True, {"pid": 4242, "phase": "ready"})])
        self.assertIn("Ready · test-model · image · http://127.0.0.1:8000", self.lines)
        self.assertEqual(server.RequestHandlerClass.__name__, "ImageHandler")
        app.close.assert_called_once()

    def test_an_image_start_the_engine_refuses_records_the_engines_kind(self):
        def start(*_):
            raise images.ImageStartFailed(test_videos.DEVICE_REFUSAL)

        seen, record, _ = self.main(start)
        self.assertEqual(seen, [])
        self.assertEqual(record["failure"]["kind"], "device")

    def test_an_image_engine_that_fails_otherwise_is_an_internal_failure(self):
        def start(*_):
            raise images.ImageFailed("image_engine_failed", "no image model")

        _, record, _ = self.main(start)
        self.assertEqual(
            record["failure"], {"kind": "internal", "message": "no image model"}
        )


class GenerateTest(unittest.TestCase):
    """`python -m server.image_generation`, which `splash generate` runs: one
    image of a held assembly's engine, written to --out."""

    def setUp(self):
        for number in (signal.SIGINT, signal.SIGTERM):
            self.addCleanup(signal.signal, number, signal.getsignal(number))
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = self.directory / "log"
        self.log.touch()
        (self.directory / "weights" / "dit-image-int8-6").mkdir(parents=True)

    def generate(self, image=True, step_seconds=0.0, fail=False, request=None,
                 out="image.png"):  # fmt: skip
        def load(*_):
            return engine(self.log, step_seconds, fail), tokenize

        with (
            mock.patch.object(images.assembly, "hold", lambda path: (path, None)),
            mock.patch.object(images, "serves", return_value=image),
            mock.patch.object(images, "load", load),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            status = images.main([
                str(self.directory), "--model", MODEL, "--binary", "splash",
                "--out", str(self.directory / out),
                "--request", request or '{"prompt": "a cat", "seed": "7", "size": "64x32", '
                '"min_generation_area": "1024"}',
            ])  # fmt: skip
            console_written()
        return status, stderr.getvalue()

    def test_the_image_is_written_once_done(self):
        status, stderr = self.generate()
        self.assertEqual(status, 0, stderr)
        picture = Image.open(self.directory / "image.png")
        self.assertEqual((picture.size, picture.tobytes()), ((64, 32), SEVEN * 64 * 32))
        self.assertIn("Image · denoise · step 6/6", stderr)
        self.assertIn("MiniMax-H3-Image Community License", stderr)
        self.assertEqual(taken(self.log)[0]["size"], "64x32")

    def test_refusals(self):
        for options, message in (
            ({"image": False}, "is not an image model"),
            ({"request": '{"prompt": "a cat", "size": "10x10"}'}, "each side"),
            ({"out": "image.jpg"}, "name a .png file"),
            ({"fail": True}, "the image VAE failed"),
        ):
            with self.subTest(options=options):
                status, stderr = self.generate(**options)
                self.assertEqual(status, 1)
                self.assertIn(message, stderr)
        self.assertFalse((self.directory / "image.png").exists())

    def test_an_assembly_without_a_variant_is_refused(self):
        (self.directory / "weights" / "dit-image-int8-6").rmdir()
        status, stderr = self.generate()
        self.assertEqual(status, 1)
        self.assertIn(
            f"holds no variant of {images.H3_IMAGE.release}: prepare it again", stderr
        )
        self.assertFalse((self.directory / "image.png").exists())


if __name__ == "__main__":
    unittest.main()
