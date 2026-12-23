import base64
import http.client
import io
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import openai
from PIL import Image
from safetensors.numpy import save_file

from dev.tests.generation_fixtures import (
    IDEOGRAM,
    QWEN,
    REFERENCES,
    VIDEO,
    Z_IMAGE,
    GenerationTestCase,
)
from server import generation_jobs
from server import server as api
from server.dialects import generation


def picture(size=(64, 32), form="PNG"):
    data = io.BytesIO()
    Image.new("RGB", size, (255, 0, 0)).save(data, form)
    return data.getvalue()


def data_url(data, content_type="image/png"):
    return f"data:{content_type};base64,{base64.b64encode(data).decode()}"


class PicturesTest(GenerationTestCase):
    def test_a_picture_is_answered_and_leaves_nothing(self):
        made = self.client.images.generate(
            model=QWEN.lower(), prompt="a cat", size="64x32", extra_body={"seed": 7}
        )
        shown = Image.open(io.BytesIO(base64.b64decode(made.data[0].b64_json)))
        self.assertEqual((shown.format, shown.size), ("PNG", (64, 32)))
        self.assertEqual((made.size, made.output_format), ("64x32", "png"))
        self.assertEqual((made.model, made.seed), (QWEN, 7))
        [header] = self.seen()
        self.assertEqual((header["seed"], header["frames"]), (7, 1))
        self.room.assert_called_once_with()
        self.assertEqual((self.files(), self.jobs.of_kind("image")), ([], []))

    def test_what_openai_sends_by_default_is_taken(self):
        made = self.client.images.generate(
            prompt="a cat",
            model=QWEN,
            n=1,
            quality="auto",
            background="auto",
            response_format="b64_json",
            moderation="low",
            size="auto",
            user="someone",
        )
        [header] = self.seen()
        self.assertEqual(made.size, f"{header['width']}x{header['height']}")
        # Chosen here, and named so that the picture can be made again.
        self.assertEqual(made.seed, header["seed"])

    def test_pictures_are_edited_from_a_form_and_from_json(self):
        self.client.images.edit(
            model=QWEN,
            image=[("a.png", picture()), ("b.jpg", picture((32, 64), "JPEG"))],
            prompt="a cat",
        )
        self.client.images.edit(model=QWEN, image=picture(), prompt="a cat")
        images = [{"image_url": data_url(picture())}] * 2
        status, _ = self.post(
            "/v1/images/edits", model=QWEN, prompt="a cat", images=images
        )
        self.assertEqual(status, 200)
        self.assertEqual([len(h["references"]) for h in self.seen()], [2, 1, 2])
        # In the shape of the first, by the program that decodes them.
        for header in self.seen():
            self.assertAlmostEqual(header["width"] / header["height"], 2, delta=0.1)

    def test_an_edit_by_ideogram_may_keep_all_that_the_model_made(self):
        image = data_url(picture((300, 290)))
        with mock.patch.object(self, "installed", {IDEOGRAM}):
            for text, status in (("maybe", 400), (False, 200), (True, 200)):
                answer = self.post(
                    "/v1/images/edits", prompt="a cat", image=image, no_snapback=text
                )
                self.assertEqual(answer[0], status, answer)
            # Of an edit alone.
            answer = self.post(
                "/v1/images/generations", prompt="a cat", no_snapback=True
            )
            self.assertEqual(answer[0], 400, answer)
        restored = {"width": 300, "height": 290, "channels": 3, "frames": 1}
        self.assertEqual(
            [each["restored"] for each in self.seen()],
            [restored, restored | {"frames": 0}],
        )

    def test_a_stream_tells_the_steps_and_then_the_picture(self):
        for make, name, given in (
            (self.client.images.generate, "image_generation", {}),
            (self.client.images.edit, "image_edit", {"image": picture()}),
        ):
            with self.subTest(name):
                self.hold()
                stream = make(
                    model=QWEN, prompt="a", size="64x32", stream=True, **given
                )
                told = []
                for event in stream:
                    if event.type == f"{name}.completed":
                        break
                    told.append(event)
                    if event.stage == "denoise":
                        self.go()
                self.assertEqual({each.type for each in told}, {f"{name}.progress"})
                self.assertEqual({each.steps for each in told}, {8})
                halfway = next(each for each in told if each.stage == "denoise")
                self.assertEqual(
                    (halfway.status, halfway.progress, halfway.step),
                    ("in_progress", 42, 5),
                )
                shown = Image.open(io.BytesIO(base64.b64decode(event.b64_json)))
                self.assertEqual((shown.size, event.size), ((64, 32), "64x32"))
                self.assertEqual((event.model, event.output_format), (QWEN, "png"))
                self.assertGreater(event.made_in, 0)
        self.until(lambda: self.jobs.of_kind("image") == [])
        self.assertEqual(self.files(), [])

    def test_a_stream_ends_with_why_there_is_no_picture(self):
        path, body = "/v1/images/generations", {"model": QWEN, "stream": True}
        # A request that is refused has none.
        self.assertEqual(self.refusal(path, **body, steps=5)[0], 400)
        (self.root / "behaviour").write_text("refuses")
        with self.assertRaises(openai.APIError) as failed:
            list(self.client.images.generate(prompt="a", **body))
        self.assertEqual(failed.exception.message, "cannot write output.png")
        self.hold()
        printed = mock.patch.object(api, "print_status")
        said = printed.start()
        self.addCleanup(printed.stop)
        with self.assertRaises(openai.APIError) as failed:
            late = {"timeout": 0.5}
            list(self.client.images.generate(prompt="a", extra_body=late, **body))
        self.assertEqual(failed.exception.message, "request timed out")
        # The console has it as it has that of a request without a stream.
        self.until(lambda: "request_timeout" in str(said.mock_calls))
        self.until(lambda: self.jobs.stats()["running"] == 0)
        self.assertEqual(self.jobs.of_kind("image"), [])

    def test_a_stream_says_the_same_again_until_nobody_reads_it(self):
        self.hold()
        with mock.patch.object(generation, "TOLD_AGAIN_SECONDS", 0.1):
            stream = self.client.images.generate(model=QWEN, prompt="a", stream=True)
            halfway = (each for each in stream if each.stage == "denoise")
            self.assertEqual(next(halfway), next(halfway))
            stream.close()
            self.until((self.root / "stopped").exists)
        self.until(lambda: self.jobs.stats()["running"] == 0)

    def test_an_adapter_is_one_of_the_servers_folder_by_name(self):
        name = "style=1.safetensors"
        save_file({"weight": np.zeros(1, np.float32)}, self.adapters / name)
        status, _ = self.post(
            "/v1/images/generations",
            model=QWEN,
            prompt="a cat",
            adapter=[name, f"{name}=0.5"],
        )
        self.assertEqual(status, 200)
        path = str(self.adapters / name)
        self.assertEqual(
            self.seen()[0]["adapters"],
            [{"path": path, "strength": 1}, {"path": path, "strength": 0.5}],
        )

    def test_an_adapter_of_an_empty_folder_is_told_of_the_folder(self):
        self.assertEqual(
            self.refusal("/v1/images/generations", model=QWEN, adapter="a.safetensors"),
            (400, "the folder of --generation-adapters holds no .safetensors file"),
        )

    def test_a_client_that_leaves_cancels_its_picture(self):
        self.hold()
        connection = http.client.HTTPConnection(*self.server.server.server_address)
        connection.request(
            "POST",
            "/v1/images/generations",
            json.dumps({"model": QWEN, "prompt": "a cat"}),
            {"Content-Type": "application/json"},
        )
        self.until(self.seen)
        connection.close()
        self.until((self.root / "stopped").exists)
        self.until(lambda: self.jobs.stats()["running"] == 0)
        self.until(lambda: self.files() == [])

    def test_a_failure_is_told_without_this_macs_folders(self):
        (self.root / "behaviour").write_text("refuses")
        self.assertEqual(
            self.refusal("/v1/images/generations", model=QWEN),
            (400, "cannot write output.png"),
        )
        # Of an engine that ends instead, the request may be fine.
        (self.root / "behaviour").write_text("crashes")
        status, message = self.refusal("/v1/images/generations", model=QWEN)
        self.assertEqual((status, "SIGABRT" in message), (500, True), message)
        # Options are told as fields.
        status, message = self.refusal(
            "/v1/images/edits", model=QWEN, image=data_url(picture((1, 100)))
        )
        self.assertEqual(status, 400)
        self.assertRegex(message, "^image.png is 1x100, .* or give a size$")
        broken = self.adapters / "broken.safetensors"
        broken.write_bytes(b"no adapter")
        status, message = self.refusal(
            "/v1/images/generations", model=QWEN, adapter=broken.name
        )
        self.assertEqual(status, 400)
        self.assertIn("adapter broken.safetensors does not open", message)
        with mock.patch.object(
            generation_jobs, "COMMAND", (sys.executable, "-c", "raise SystemExit(3)")
        ):
            status, message = self.refusal("/v1/images/generations", model=QWEN)
        self.assertEqual(status, 500)

    def test_a_command_that_cannot_run_fails_its_job_alone(self):
        missing = (str(self.root / "missing"),)
        with mock.patch.object(generation_jobs, "COMMAND", missing):
            status, message = self.refusal("/v1/images/generations", model=QWEN)
            video = self.ended(self.client.videos.create(prompt="a cat"))
        self.assertEqual((status, message), (500, "internal server error"))
        self.assertEqual((video.status, video.error.message), ("failed", message))
        status, _ = self.post("/v1/images/generations", model=QWEN, prompt="a cat")
        self.assertEqual((status, self.files()), (200, []))

    def test_the_deadline_of_a_request_ends_its_picture(self):
        self.hold()
        status, _ = self.refusal("/v1/images/generations", model=QWEN, timeout=0.2)
        self.assertEqual(status, 504)
        # Of a form too, whose fields are texts.
        with self.assertRaises(openai.InternalServerError) as refused:
            self.client.images.edit(
                model=QWEN, image=picture(), prompt="a", extra_body={"timeout": 0.2}
            )
        self.assertEqual(refused.exception.status_code, 504)
        self.until(lambda: self.jobs.stats()["running"] == 0)

    def test_what_cannot_be_honored_is_refused(self):
        (self.adapters / "style.safetensors").touch()
        path = "/v1/images/generations"
        for body, message in (
            ({"n": 2}, "n must be 1"),
            ({"stream": "maybe"}, "stream must be true or false"),
            ({"response_format": "url"}, "response_format must be b64_json"),
            ({"style": "vivid"}, "style is not supported"),
            ({"seconds": 4}, "seconds is not supported"),
            ({"output": "/tmp/x.png"}, "output is not supported"),
            ({"size": "64"}, "size must be"),
            ({"size": [64, 32]}, "size is given more than once"),
            ({"seed": "x"}, "seed"),
            ({"seed": {"a": 1}}, "seed must be text, a number"),
            ({"prompt": "  "}, "the prompt is empty"),
            ({"prompt": "a\0"}, "prompt must be valid"),
            ({"prompt": "\ud800"}, "prompt must be valid"),
            ({"prompt": "a" * 32_001}, "at most 32,000 characters"),
            ({"model": VIDEO}, "makes no images"),
            ({"adapter": "../secret.safetensors"}, "adapter must be NAME"),
            (
                {"adapter": str(self.root / "secret.safetensors")},
                "adapter must be NAME",
            ),
        ):
            with self.subTest(body=str(body)[:60]):
                status, said = self.refusal(path, **{"model": QWEN, **body})
                self.assertEqual(status, 400)
                self.assertIn(message, said)
        path = "/v1/images/edits"
        self.assertEqual(self.refusal(path, model=QWEN), (400, "image is required"))
        self.assertEqual(
            self.refusal(path, model=QWEN, images=[data_url(b"")] * 65),
            (400, "images is given more than 64 times"),
        )
        for image in (
            "/etc/passwd",
            "file:///etc/passwd",
            "http://localhost/a.png",
            "data:image/png,plain",
            "data:image/png;base64,$",
        ):
            with self.subTest(image=image):
                status, said = self.refusal(path, model=QWEN, image=image)
                self.assertEqual(status, 400)
                self.assertRegex(said, "^image must be a file|not valid base64")
        self.installed = {*self.installed, Z_IMAGE}
        status, said = self.refusal(path, model=Z_IMAGE, image=data_url(picture()))
        self.assertEqual((status, f"{Z_IMAGE} takes no" in said), (400, True), said)
        self.assertEqual((self.seen(), self.jobs.of_kind("image")), ([], []))

    def test_only_what_is_installed_runs(self):
        path = "/v1/images/generations"
        self.assertEqual(self.refusal(path, model="gpt-image-1")[0], 404)
        self.installed = {VIDEO}
        status, said = self.refusal(path, model=QWEN)
        self.assertEqual((status, QWEN in said), (404, True))
        self.assertEqual(self.refusal(path), (404, "no installed model makes images"))

    def test_a_slow_reader_of_a_stream_gets_the_whole_picture(self):
        # A write as a whole has so long, and a picture takes longer to read.
        with mock.patch.object(api, "HTTP_IO_TIMEOUT", 0.4):
            connection = http.client.HTTPConnection(*self.server.server.server_address)
            self.addCleanup(connection.close)
            body = {"model": QWEN, "prompt": "a", "stream": True}
            noise = np.random.default_rng(0).bytes(3 << 20)
            with mock.patch.object(
                generation, "_made", return_value={"b64": noise.hex()}
            ):
                connection.request(
                    "POST",
                    "/v1/images/generations",
                    json.dumps(body),
                    {"Content-Type": "application/json"},
                )
                response, read = connection.getresponse(), 0
                while chunk := response.read1(1 << 18):
                    read += len(chunk)
                    time.sleep(0.05)
        self.assertGreater(read, 6 << 20)


class VideosTest(GenerationTestCase):
    def test_a_stream_has_the_job_and_ends_it_with_its_request(self):
        def ask():
            connection = http.client.HTTPConnection(*self.server.server.server_address)
            self.addCleanup(connection.close)
            body = json.dumps({"prompt": "a cat", "stream": True, "size": "64x32"})
            headers = {"Content-Type": "application/json"}
            connection.request("POST", "/v1/videos", body, headers)
            return connection, connection.getresponse()

        def events(response):
            lines = iter(response.readline, b"")
            return (json.loads(x[6:]) for x in lines if x.startswith(b"data: "))

        self.hold()
        connection, response = ask()
        halfway = next(e for e in events(response) if e["stage"] == "denoise")
        self.assertEqual((halfway["type"], halfway["step"]), ("video.progress", 4))
        [job] = self.jobs.of_kind("video")
        self.assertEqual(halfway["id"], job.id)
        # Not by a word of its client's, which may be gone without one.
        response.close()
        connection.close()
        self.until((self.root / "stopped").exists)
        self.until(lambda: not self.jobs.of_kind("video"))
        self.go()
        _, response = ask()
        *_, made = events(response)
        self.assertEqual(
            (made["type"], made["status"]), ("video.completed", "completed")
        )
        self.assertGreater(made["made_in"], 0)
        self.assertTrue(self.client.videos.download_content(made["id"]).read())
        (self.root / "behaviour").write_text("refuses")
        _, response = ask()
        *_, failed = events(response)
        self.assertEqual(failed["error"]["message"], "cannot write output.mp4")
        # Another client may delete it meanwhile.
        self.hold()
        _, response = ask()
        told = events(response)
        self.client.videos.delete(next(told)["id"])
        *_, deleted = told
        self.assertEqual(deleted["error"]["code"], "not_found_error")

    def test_a_video_is_a_job(self):
        self.hold()
        video = self.client.videos.create(
            model=VIDEO, prompt="a cat", seconds="4", size="64x32"
        )
        self.assertIn(video.status, ("queued", "in_progress"))
        self.assertEqual((video.seconds, video.size), ("4", "64x32"))
        halfway = self.until(
            lambda: (now := self.client.videos.retrieve(video.id)).progress and now
        )
        self.assertEqual((halfway.status, halfway.completed_at), ("in_progress", None))
        self.assertTrue(0 < halfway.progress < 50)
        self.assertEqual(
            (halfway.stage, halfway.step, halfway.steps), ("denoise", 4, 6)
        )
        with self.assertRaises(openai.ConflictError):
            self.client.videos.download_content(video.id)
        self.go()
        done = self.ended(video)
        self.assertEqual(
            (done.status, done.progress, done.error), ("completed", 100, None)
        )
        self.assertEqual((done.stage, done.step), (None, None))
        content = self.client.videos.download_content(video.id)
        self.assertEqual(content.response.headers["Content-Type"], "video/mp4")
        self.assertEqual(Image.open(io.BytesIO(content.read())).size, (64, 32))
        self.assertEqual(self.files(), ["output.mp4"])
        self.assertTrue(self.client.videos.delete(video.id).deleted)
        self.assertEqual(self.files(), [])
        with self.assertRaises(openai.NotFoundError):
            self.client.videos.retrieve(video.id)

    def test_the_time_it_took_is_without_the_wait_for_others(self):
        self.hold()
        first, second = (self.client.videos.create(prompt="a cat") for _ in range(2))
        self.until(self.seen)
        time.sleep(1.5)
        self.go()
        first, second = self.ended(first), self.ended(second)
        self.assertGreaterEqual(first.made_in, 1.5)
        self.assertLess(second.made_in, 1.5)

    def test_a_video_starts_from_and_ends_on_pictures(self):
        made = self.client.videos.create_and_poll(
            prompt="a cat",
            input_reference=("a.png", picture(), "image/png"),
            extra_body={"seed": 7},
            poll_interval_ms=10,
        )
        self.assertEqual((made.status, made.seed), ("completed", 7))
        url = data_url(picture())
        for given in (
            {"input_reference": {"image_url": url}},
            {"first_frame": url, "last_frame": url},
        ):
            status, video = self.post("/v1/videos", prompt="a cat", **given)
            self.assertEqual((status, video["model"]), (200, VIDEO))
        self.until(lambda: len(self.seen()) == 3)
        frames = [[k["frame"] for k in h["keyframes"]] for h in self.seen()]
        self.assertEqual(frames, [[0], [0], [0, 123]])

    def test_references_choose_the_model_that_takes_them(self):
        url = data_url(picture())
        self.assertRegex(
            self.refusal("/v1/videos", reference=url, first_frame=url)[1],
            "^images to start from, .* do not go with reference: ",
        )
        # It says of a file that is none what it is not, by the client's name.
        status, video = self.post(
            "/v1/videos",
            prompt="a cat",
            reference=[data_url(b"no sound", "audio/wav"), url],
        )
        self.assertEqual((status, video["model"]), (200, REFERENCES))
        job = self.jobs.of_kind("video")[0]
        given = [path.name for path in job.args.reference]
        self.assertEqual(given, ["reference-1.wav", "reference-2.png"])
        self.assertTrue(job.ended.wait(30))
        self.assertEqual((job.status, job.error.status), ("failed", 400))
        self.assertIn("reference-1.wav", job.error.message)
        self.assertNotIn(str(job.folder), job.error.message)

    def test_a_video_model_runs_only_with_what_it_needs(self):
        missing = "no installed model makes videos"
        self.installed = {REFERENCES}
        self.assertEqual(self.refusal("/v1/videos"), (404, missing))
        self.installed = {VIDEO}
        self.assertEqual(
            self.refusal("/v1/videos", reference=data_url(picture())),
            (404, f"{missing} from references"),
        )

    def test_a_sound_has_the_suffix_macos_reads_it_by(self):
        types = (
            "audio/wav",
            "audio/x-wav",
            "audio/wave",
            "Audio/vnd.wave",
            "audio/x-pn-wav",
        )
        sounds = [data_url(b"a sound", content_type) for content_type in types]
        status, _ = self.post("/v1/videos", prompt="a cat", reference=sounds)
        self.assertEqual(status, 200)
        [job] = self.jobs.of_kind("video")
        self.assertEqual({path.suffix for path in job.args.reference}, {".wav"})

    def test_a_failure_is_the_jobs(self):
        (self.root / "behaviour").write_text("refuses")
        failed = self.ended(self.client.videos.create(prompt="a cat"))
        self.assertEqual(failed.status, "failed")
        self.assertEqual(
            (failed.error.code, failed.error.message),
            ("generation_failed", "cannot write output.mp4"),
        )
        self.assertEqual(self.files(), [])
        why = "the video failed: cannot write output.mp4"
        with self.assertRaisesRegex(openai.ConflictError, why):
            self.client.videos.download_content(failed.id)

    def test_a_switch_of_the_command_is_true_or_false(self):
        for name in ("fast_decoder", "sparse_attention", "disable_ane"):
            with self.subTest(field=name):
                before = len(self.jobs.of_kind("video"))
                for text, status in (("maybe", 400), (False, 200), (True, 200)):
                    answer = self.post("/v1/videos", prompt="a cat", **{name: text})
                    self.assertEqual(answer[0], status, answer)
                made = [
                    getattr(job.args, name)
                    for job in self.jobs.of_kind("video")[before:]
                ]
                self.assertEqual(made, [False, True])
        path = "/v1/images/generations"
        self.post(path, model=QWEN, prompt="a cat", disable_ane=True)
        self.assertFalse(self.seen()[-1]["ane"])

    def test_attention_computes_in_what_a_request_asks_for(self):
        for asked, status in (("auto", 400), ("int8", 200), ("bf16", 200)):
            answer = self.post(
                "/v1/videos", prompt="a cat", attention_activations=asked
            )
            self.assertEqual(answer[0], status, answer)
        self.post("/v1/videos", prompt="a cat")
        made = [job.args.attention_activations for job in self.jobs.of_kind("video")]
        self.assertEqual(made, ["int8", "bf16", None])

    def test_a_video_is_made_in_the_steps_asked_for(self):
        self.assertEqual(self.client.videos.create(prompt="a cat").steps, 6)
        video = self.client.videos.create(prompt="a cat", extra_body={"steps": 2})
        self.assertEqual(self.ended(video).steps, 2)
        self.assertEqual(len(self.seen()[-1]["steps"]), 2)
        status, message = self.refusal("/v1/videos", steps=3)
        self.assertEqual(status, 400)
        self.assertIn("steps", message)
        self.assertEqual(len(self.jobs.of_kind("video")), 2)
        self.assertEqual(
            self.refusal("/v1/images/generations", model=QWEN, steps=6),
            (400, f"{QWEN} makes an image in 8 or 4 steps, not 6"),
        )
        # What so many steps need is downloaded by no request.
        self.lacking = (4,)
        self.assertEqual(
            self.refusal("/v1/images/generations", model=QWEN, steps=4),
            (
                404,
                f"model {QWEN} is not installed for 4 steps: splash generate installs "
                "what they need with their first use",
            ),
        )
        self.assertEqual(self.jobs.of_kind("image"), [])

    def test_videos_are_made_in_turn_and_no_more_wait_than_may(self):
        self.hold()
        with mock.patch.object(generation_jobs, "MAX_WAITING", 2):
            first = self.client.videos.create(prompt="1")
            self.until(self.seen)
            waiting = [self.client.videos.create(prompt=str(i)) for i in (2, 3)]
            status, _, payload = self.server.request(
                "POST", "/v1/videos", {"prompt": "4"}
            )
            self.assertEqual(status, 503, payload)
            self.assertIn(b"generation_overloaded", payload)
            _, _, status = self.server.request("GET", "/status")
        self.assertEqual(
            json.loads(status)["generation"],
            {
                "running": 1,
                "waiting": 2,
                "waiting_capacity": 2,
                "kept": 0,
                "kept_capacity": generation_jobs.MAX_KEPT,
            },
        )
        # One that waits goes at once, and the engine never hears of it.
        self.client.videos.delete(waiting[0].id)
        self.go()
        done = [self.ended(first), self.ended(waiting[1])]
        self.assertLess(done[0].completed_at, done[1].completed_at + 1)
        self.assertEqual([h["seed"] for h in self.seen()], [v.seed for v in done])
        # The time of the chat model's requests is told without theirs.
        times = self.server.app.latencies.snapshot()
        self.assertEqual(times["http_request"]["count"], 0)

    def test_deleting_a_video_stops_it(self):
        self.hold()
        video = self.client.videos.create(prompt="a cat")
        self.until(self.seen)
        self.client.videos.delete(video.id)
        self.until((self.root / "stopped").exists)
        self.until(lambda: self.files() == [])
        self.assertEqual(self.client.videos.list().data, [])

    def test_the_last_videos_stay_and_are_listed_in_pages(self):
        with mock.patch.object(generation_jobs, "MAX_KEPT", 2):
            videos = [self.client.videos.create(prompt=str(i)) for i in range(3)]
            self.ended(videos[2])
            # A picture takes no video's place.
            self.client.images.generate(model=QWEN, prompt="a cat")
        kept = [videos[2].id, videos[1].id]
        self.assertEqual([v.id for v in self.client.videos.list()], kept)
        self.assertEqual([v.id for v in self.client.videos.list(limit=1)], kept)
        listed = self.client.videos.list(order="asc", limit=1)
        self.assertEqual(
            ([v.id for v in listed.data], listed.has_more), (kept[1:], True)
        )
        self.assertEqual(self.files(), ["output.mp4"] * 2)
        for query in ("limit=0", "limit=x", "order=up"):
            status, _, _ = self.server.request("GET", f"/v1/videos?{query}")
            self.assertEqual(status, 400)
        status, _, _ = self.server.request("GET", "/v1/videos?after=video_0")
        self.assertEqual(status, 404)

    def test_a_video_outlives_its_file(self):
        """macOS deletes a temporary file that nobody read for three days."""
        video = self.ended(self.client.videos.create(prompt="a cat", size="64x32"))
        [file] = Path(self.jobs._root.name).glob("*/output.mp4")
        made = file.read_bytes()
        file.unlink()
        for _ in range(2):
            content = self.client.videos.download_content(video.id)
            self.assertEqual(content.read(), made)
        [job] = self.jobs.of_kind("video")
        self.client.videos.delete(video.id)
        self.assertIsNone(job.made)


class ServerTest(GenerationTestCase):
    def test_the_models_that_are_installed_follow_the_chat_model(self):
        listed = self.client.models.list().data
        self.assertEqual(listed[0].id, "test-model")
        self.assertEqual({model.id for model in listed[1:]}, self.installed)
        kinds = {model.id: model.output_modalities for model in listed[1:]}
        self.assertEqual((kinds[QWEN], kinds[VIDEO]), (["image"], ["video"]))
        self.assertEqual(self.client.models.retrieve(QWEN).id, QWEN)
        # What each can be asked for, which no chat model has.
        self.assertFalse(hasattr(listed[0], "generation"))
        self.lacking = (4,)
        asked = {m.id: m.generation for m in self.client.models.list().data[1:]}
        self.assertEqual(
            asked[QWEN],
            {
                "title": "Qwen-Image-2.1",
                "weights": "INT8",
                "steps": [
                    {"steps": 8, "installed": True},
                    {"steps": 4, "installed": False},
                ],
                "size": "2048x2048",
                "max_pixels": 2400 * 1792,
                "picture": {"field": "image", "required": False},
                "license": {
                    "url": "https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/"
                    "LICENSE",
                    "notice": "It is licensed for research and evaluation alone, and "
                    "commercial use takes a separate license from Qwen",
                    "limits_use": True,
                },
            },
        )
        fields = [asked[name]["picture"]["field"] for name in (VIDEO, REFERENCES)]
        self.assertEqual(fields, ["first_frame", "reference"])
        for name, takes in (
            (Z_IMAGE, ["text"]),
            (QWEN, ["text", "image"]),
            (VIDEO, ["text", "image"]),
            (REFERENCES, ["text", "image", "video", "audio"]),
        ):
            model = generation.listed(generation.generation_models.named(name))
            self.assertEqual(model["input_modalities"], takes)
        # TypeSafe's list is of what answers its questions.
        _, _, payload = self.server.request("GET", "/v1/models")
        self.assertEqual(
            [model["name"] for model in json.loads(payload)["models"]], ["test-model"]
        )

    def test_a_stopping_server_ends_its_jobs_and_leaves_no_files(self):
        for name in ("print_status", "log_unexpected"):
            patch = mock.patch.object(generation_jobs, name)
            self.addCleanup(patch.stop)
            patch.start()
        said, unexpected = generation_jobs.print_status, generation_jobs.log_unexpected
        made = self.ended(self.client.videos.create(prompt="a cat"))
        self.hold()
        stopped = [self.client.videos.create(prompt="a cat") for _ in range(2)]
        self.until(lambda: len(self.seen()) == 2)
        # At once, while the chat model's requests may still finish.
        with mock.patch.object(self.server.server, "serve_forever"):
            api._drain(
                self.server.server,
                mock.Mock(drain=lambda _: threading.Event().wait()),
                60,
            )
        self.until((self.root / "stopped").exists)
        for video in stopped:
            video = self.client.videos.retrieve(video.id)
            self.assertEqual(
                (video.status, video.error.code), ("failed", "server_shutdown")
            )
        self.assertEqual(self.refusal("/v1/videos")[0], 503)
        # What is made can still be fetched.
        self.assertTrue(self.client.videos.download_content(made.id).read())
        root = Path(self.jobs._root.name)
        self.jobs.close()
        # Nor by a request that comes later still, and a stop is no error.
        self.assertGreaterEqual(self.refusal("/v1/videos")[0], 500)
        self.assertFalse(root.exists())
        self.assertFalse([call for call in said.mock_calls if call.kwargs.get("error")])
        unexpected.assert_not_called()

    def test_a_program_that_ends_as_it_is_stopped_is_no_error(self):
        program = mock.Mock(**{"poll.return_value": 0})
        ending = mock.PropertyMock(side_effect=[program, None])
        with mock.patch.object(generation_jobs.Job, "process", ending, create=True):
            job = object.__new__(generation_jobs.Job)
            self.assertTrue(generation_jobs._stop(job))
        program.terminate.assert_called_once_with()

    def test_a_server_without_the_option_makes_none(self):
        self.server.server.generation_jobs = None
        for method, path in (
            ("POST", "/v1/images/generations"),
            ("POST", "/v1/images/edits"),
            ("POST", "/v1/videos"),
            ("GET", "/v1/videos"),
            ("GET", "/v1/videos/video_0"),
            ("DELETE", "/v1/videos/video_0"),
        ):
            # Whatever the body is, which is not read.
            body = [] if method == "POST" else None
            with mock.patch.object(api, "print_status") as said:
                status, _, payload = self.server.request(method, path, body)
            self.assertEqual((status, b"--generation" in payload), (404, True), path)
            said.assert_not_called()
        self.assertEqual(len(self.client.models.list().data), 1)
        _, _, status = self.server.request("GET", "/status")
        self.assertIsNone(json.loads(status)["generation"])

    def test_a_form_is_for_these_requests_and_no_larger_than_a_body_may_be(self):
        form = b'--b\r\nContent-Disposition: form-data; name="prompt"\r\n\r\na\r\n--b--'
        headers = {"Content-Type": "multipart/form-data; boundary=b"}
        connection = http.client.HTTPConnection(*self.server.server.server_address)

        def post(path, headers=headers):
            connection.request("POST", path, form, headers)
            answer = connection.getresponse()
            return answer.status, json.loads(answer.read())

        self.assertEqual(post("/v1/chat/completions")[0], 415)
        self.assertEqual(
            post("/v1/videos", {"Content-Type": "multipart/form-data"})[0], 415
        )
        self.assertEqual(post("/v1/videos")[0], 200)
        self.server.server.max_request_bytes = len(form) - 1
        self.assertEqual(post("/v1/videos")[0], 413)


if __name__ == "__main__":
    unittest.main()
