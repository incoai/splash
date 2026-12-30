import base64
import json
import unittest
from contextlib import closing, contextmanager
from pathlib import Path
from unittest import mock

import httpx

from dev.tests.server.test_images import image_message, png_bytes
from dev.tests.server_fixtures import (
    FakeRuntime,
    HarnessTestCase,
    Plan,
    bpe_tokenizer,
    serve_context,
)
from server import systemone_images
from server.chat_format import QWEN
from server.chat_templates import ChatTemplates

PATH = "/v1/systemone"
IMAGES = "TypeSafe-Danger-Zone-Images"
SCREEN = "<image:0123456789abcdef0123456789abcdef>"
SAMPLE = "comparison-image"
LEVEL = "level-example"
RED, BLUE, GREEN = (255, 0, 0), (0, 0, 255), (0, 255, 0)


def asset(color):
    data = base64.b64encode(png_bytes(320, 320, color)).decode()
    return {"type": "image", "format": "png", "data_base64": data}


def batch(**fields):
    return {
        "model": "test-model",
        "state": {"screen": SCREEN},
        "questions": {"visible": {"type": "noul"}},
        "assets": {SCREEN: asset(RED)},
        **fields,
    }


def multipart(body):
    """The SDK sends a JSON request part followed by the images it names."""
    assets, files = {}, {}
    for i, (ref, image) in enumerate(body["assets"].items()):
        name = f"asset-{i}"
        assets[ref] = {"type": "image", "part": name}
        files[name] = (name, base64.b64decode(image["data_base64"]), "image/png")
    request = json.dumps(body | {"assets": assets}, ensure_ascii=False)
    return {"request": (None, request, "application/json"), **files}


class SystemOneVisionTests(HarnessTestCase):
    @classmethod
    def setUpClass(cls):
        template = Path(__file__).resolve().parents[1] / "fixtures/chat_templates"
        cls.tokenizer = bpe_tokenizer(
            "assistant",
            (
                "<|im_start|>",
                "<|im_end|>",
                "<|vision_start|>",
                "<|vision_end|>",
                QWEN.image_pad,
            ),
            ("<think>", "</think>"),
            (template / "qwen38.jinja").read_text(),
            eos_token="<|im_end|>",
        )
        cls.templates = ChatTemplates(cls.tokenizer)

    def serve(self, *plans, vision=True):
        runtime = FakeRuntime(*plans)
        self.http = self.harness(
            runtime,
            tokenizer=self.tokenizer,
            chat_templates=self.templates,
            max_context=8192,
            vision=vision,
        )
        return runtime

    @contextmanager
    def send(self, body, *, header="true", upload=False):
        fields = {"files": multipart(body)} if upload else {"json": body}
        request = httpx.Request("POST", PATH, **fields)
        if header is not None:
            request.headers[IMAGES] = header
        with closing(self.http.connection()) as connection:
            connection.request("POST", PATH, request.read(), request.headers)
            yield connection

    def post(self, body, status=200, **options):
        with self.send(body, **options) as connection:
            response = connection.getresponse()
            payload = response.read()
            self.assertEqual(response.status, status, payload)
            self.assertTrue(response.getheader("x-typesafe-request-id"))
            return json.loads(payload)

    def prompt(self, request, *colors):
        """Check the pixels and the 100 Qwen tokens of each 320x320 image in place."""
        tokens, spans = request.frame.prompt_tokens, request.frame.image_spans
        pad = self.tokenizer.convert_tokens_to_ids(QWEN.image_pad)
        self.assertEqual([span.tokens for span in spans], [100] * len(colors))
        self.assertEqual(
            [i for i, token in enumerate(tokens) if token == pad],
            [span.offset + i for span in spans for i in range(span.tokens)],
        )
        for index, color in enumerate(colors):
            self.assertEqual(request.pixel_provider(index)[:3], bytes(color))
        text = self.tokenizer.decode(tokens)
        for ref in (SCREEN, SAMPLE, LEVEL, "data:image/", "iVBORw0KGgo"):
            self.assertNotIn(ref, text)
        image = "<|vision_start|>" + QWEN.image_pad * 100 + "<|vision_end|>"
        return text.replace(image, "[image]")

    def assert_usage(self, result, output_tokens):
        total = sum(len(frame.prompt_tokens) for frame in self.http.frames)
        self.assertEqual(
            result["usage"], {"input_tokens": total, "output_tokens": output_tokens}
        )

    def test_each_score_sees_its_own_references_in_place(self):
        runtime = self.serve(
            Plan(logits=(0, 2)), Plan(logits=(0, 0)), Plan(logits=(0, 0, 0))
        )
        levels = ["empty", {"examples": [LEVEL, f"again {LEVEL} here"]}, "full"]
        body = batch(
            state={"views": [f"first {SCREEN} then {SCREEN} end", QWEN.image_pad]},
            questions={
                "match": {
                    "type": "choice",
                    "instructions": {"compare": f"see {SAMPLE} above"},
                    "criteria": {"same": [f"like {SAMPLE} here"], "different": None},
                },
                "visible": {"type": "noul"},
                "rating": {"type": "score", "criteria": levels},
            },
            assets={LEVEL: asset(GREEN), SAMPLE: asset(BLUE), SCREEN: asset(RED)},
        )
        result = self.post(body)
        answers = result["answers"]
        self.assertEqual(answers["match"]["choice"], "different")
        self.assertEqual(answers["visible"], {"type": "noul", "noul": 0.5})
        self.assertEqual(answers["rating"]["score"], 1.0)
        self.assertEqual(answers["rating"]["legend"], dict(zip("012", levels)))
        self.assert_usage(result, 0)
        choice, noul, score = runtime.requests
        last_shared = choice.frame.image_spans[1]
        end = last_shared.offset + last_shared.tokens
        for frame in self.http.frames:
            self.assertEqual(frame.head_tokens, (end + 31) // 32 * 32)
        for frame, slots in zip(self.http.frames, ("AB", "AB", "ABC"), strict=True):
            self.assertEqual(frame.logical_max_output_tokens, 0)
            self.assertEqual(self.tokenizer.decode(frame.score_tokens), slots)
        compare = self.prompt(choice, RED, RED, BLUE, BLUE)
        rating = self.prompt(score, RED, RED, GREEN, GREEN)
        for text in (compare, self.prompt(noul, RED, RED), rating):
            self.assertIn("first [image] then [image] end", text)
            self.assertIn(QWEN.image_pad, text)
        self.assertIn("see [image] above", compare)
        self.assertIn("like [image] here", compare)
        self.assertIn("again [image] here", rating)

    def test_cache_distinguishes_pixels_across_json_and_multipart(self):
        runtime = self.serve(*(Plan(logits=(0, 1)) for _ in range(3)))
        body = batch(
            state=[SCREEN, f"对照 {SAMPLE}"],
            assets={SAMPLE: asset(BLUE), SCREEN: asset(RED)},
            cache_salt="session",
        )
        result = self.post(body)
        self.assertEqual(self.post(body, upload=True), result)
        body["assets"][SCREEN] = asset(GREEN)
        self.post(body, upload=True)
        first, again, changed = self.http.frames
        self.assertEqual(first.prompt_tokens, again.prompt_tokens)
        self.assertEqual(first.image_spans, again.image_spans)
        self.assertEqual(first.cache_salt, again.cache_salt)
        self.assertNotEqual(first.cache_salt, 0)
        last = first.image_spans[-1]
        self.assertGreaterEqual(first.head_tokens, last.offset + last.tokens)
        self.assertEqual(first.prompt_tokens, changed.prompt_tokens)
        self.assertNotEqual(first.image_spans[0], changed.image_spans[0])
        self.assertEqual(first.image_spans[1], changed.image_spans[1])
        for request, color in zip(runtime.requests, (RED, RED, GREEN)):
            self.prompt(request, color, BLUE)
        self.assertEqual(self.http.get("/status")["image_cache"]["entries"], 3)

    def test_source_cache_follows_file_content_and_salt_across_upload_formats(self):
        self.serve(*(Plan(logits=(1, 0)) for _ in range(4)))
        body = batch(cache_salt="one")
        self.assertNotIn("systemone_uploads", vars(self.http.app))
        with mock.patch.object(
            systemone_images, "_process", wraps=systemone_images._process
        ) as decode:
            self.post(body)
            self.assertEqual(decode.call_count, 1)
            body["state"] = {"screen": "new-ref"}
            body["assets"] = {"new-ref": body["assets"][SCREEN]}
            self.post(body, upload=True)
            self.assertEqual(decode.call_count, 1)
            body["cache_salt"] = "two"
            self.post(body)
            self.assertEqual(decode.call_count, 2)
            body["assets"]["new-ref"] = asset(BLUE)
            self.post(body)
            self.assertEqual(decode.call_count, 3)

    def test_only_the_box_generates_in_a_mixed_batch(self):
        tokens = self.tokenizer.encode("[100,200,750,900]", add_special_tokens=False)
        runtime = self.serve(Plan([tokens]), Plan(logits=(1, 0)))
        body = batch(
            state="A red panel",
            questions={
                "panel": {"type": "box", "instructions": f"Find it in {SCREEN}."},
                "red": {"type": "noul", "instructions": "Does the text say red?"},
            },
        )
        result = self.post(body)
        box, noul = runtime.requests
        self.assertIn("Find it in [image].", self.prompt(box, RED))
        self.assertEqual(box.frame.score_tokens, ())
        self.assertGreaterEqual(box.frame.logical_max_output_tokens, len(tokens))
        self.assertEqual(noul.frame.image_spans, ())
        self.assertIsNone(noul.pixel_provider)
        self.assertEqual(len(noul.frame.score_tokens), 2)
        self.assertEqual(noul.frame.logical_max_output_tokens, 0)
        self.assertGreater(result["answers"]["red"]["noul"], 0.5)
        self.assertEqual(
            result["answers"]["panel"],
            {
                "type": "box",
                "box": {"top": 0.2, "bottom": 0.9, "left": 0.1, "right": 0.75},
                "confidence": None,
            },
        )
        self.assert_usage(result, len(tokens))

    def test_a_box_cannot_use_an_image_only_another_question_sees(self):
        runtime = self.serve()
        box = {"type": "box", "instructions": "Locate the button"}
        body = batch(
            state="A toolbar",
            questions={
                "seen": {"type": "noul", "instructions": f"Button in {SCREEN}?"},
                "location": box,
            },
        )
        error = self.post(body, status=400)
        self.assertIn("image", error["detail"]["message"])
        del body["assets"]
        self.post(body | {"questions": {"location": box}}, status=400)
        self.assertEqual(runtime.requests, [])

    def test_bad_or_unused_images_reject_the_whole_batch_before_inference(self):
        runtime = self.serve()
        body = batch()
        for header, upload in ((None, False), ("false", True)):
            with self.subTest(header=header):
                error = self.post(body, status=400, header=header, upload=upload)
                self.assertEqual(
                    error,
                    {"detail": {"message": f"images and box require {IMAGES}: true"}},
                )
        url = "data:image/png;base64," + body["assets"][SCREEN]["data_base64"]
        error = self.post(batch(assets=None, images=[url]), status=400)
        self.assertEqual(error["detail"]["message"], "Unknown top-level field: images")
        error = self.post(
            batch(assets={SCREEN: asset(RED), SAMPLE: asset(BLUE)}), status=400
        )
        self.assertEqual(error["detail"]["message"], "unreferenced image asset")
        for data in ("*bad*", base64.b64encode(b"not an image").decode()):
            with self.subTest(data=data):
                body = batch(
                    questions={
                        "first": {"type": "noul"},
                        "second": {"type": "noul", "instructions": SAMPLE},
                    },
                    assets={
                        SCREEN: asset(RED),
                        SAMPLE: {"type": "image", "format": "png", "data_base64": data},
                    },
                )
                error = self.post(body, status=400)
                self.assertIn("image", error["detail"]["message"])
                self.assertNotIn(data, error["detail"]["message"])
        self.assertEqual(runtime.requests, [])
        self._wait_for_http_active(self.http.server.request_bodies, 0)

    def test_expanded_images_must_fit_even_in_the_last_question(self):
        runtime = self.serve(*(Plan(logits=(0, 1)) for _ in range(4)))
        body = batch(
            questions={
                "short": {"type": "noul"},
                "long": {"type": "noul", "instructions": f"Compare with {SCREEN}"},
            }
        )
        self.post(body)
        length = len(self.http.frames[-1].prompt_tokens)
        serve_context(self.http.app, length)
        self.post(body)
        serve_context(self.http.app, length - 1)
        error = self.post(body, status=400)
        self.assertEqual(error["detail"]["code"], "max_tokens_exceeded")
        self.assertIn(f"{length} tokens > {length - 1}", error["detail"]["message"])
        self.assertEqual(len(runtime.requests), 4)

    def test_disconnect_keeps_one_charge_until_the_last_pixel_read(self):
        blocked = Plan(logits=(0, 1), block=True)
        runtime = self.serve(Plan(logits=(0, 1)), blocked)
        body = batch(
            state=[SCREEN, SCREEN],
            questions={name: {"type": "noul"} for name in ("first", "blocked", "last")},
        )
        with self.send(body):
            self.assertTrue(blocked.started.wait(3))
        self.assertTrue(blocked.ended.wait(2))
        self._wait_for_http_active(self.http.server.requests, 0)
        self.assertEqual(runtime.cancel_count, 1)
        self.assertEqual(len(runtime.requests), 2)
        # A pixel read can outlive cancellation. Drop both archived calls, keeping one read.
        pixels = runtime.requests[-1].pixel_provider
        runtime.requests.clear()
        runtime.calls.clear()
        budget = self.http.server.request_bodies
        source = "data:image/png;base64," + body["assets"][SCREEN]["data_base64"]
        self.assertEqual(budget.stats()["active"], len(source))
        self.assertEqual(pixels(1)[:3], bytes(RED))
        del pixels
        self._wait_for_http_active(budget, 0)

    def test_a_text_only_model_still_scores_literal_references(self):
        runtime = self.serve(Plan(logits=(0, 0)), vision=False)
        self.post(batch(), status=400)
        self.assertEqual(runtime.requests, [])
        body = batch()
        del body["assets"]
        result = self.http.post(PATH, body)
        self.assertEqual(result["model"], "test-model")
        self.assert_usage(result, 0)
        (frame,) = self.http.frames
        self.assertEqual(frame.image_spans, ())
        self.assertIn(SCREEN, self.tokenizer.decode(frame.prompt_tokens))

    def test_a_reference_in_a_label_stays_text_even_as_a_default_description(self):
        self.serve(Plan(logits=(1, 0)))
        body = batch(
            state={SCREEN: "evidence"},
            questions={
                SCREEN: {
                    "type": "choice",
                    "criteria": {SCREEN: None, "different": SCREEN},
                }
            },
        )
        answer = self.post(body)["answers"][SCREEN]
        self.assertEqual(answer["choice"], SCREEN)
        (frame,) = self.http.frames
        self.assertEqual(len(frame.image_spans), 1)
        text = self.tokenizer.decode(frame.prompt_tokens)
        self.assertEqual(text.count(SCREEN), 3)

    def test_conflicting_models_or_image_headers_never_start_a_job(self):
        runtime = self.serve()
        for suffix in ("?model=other", "?model=test-model&model=test-model"):
            status, _, payload = self.http.request(
                "POST",
                PATH + suffix,
                batch(),
                {"Content-Type": "application/json", IMAGES: "true"},
            )
            self.assertEqual(status, 400)
            self.assertIn("model", json.loads(payload)["detail"]["message"])
        with closing(self.http.connection()) as connection:
            raw = json.dumps(batch()).encode()
            connection.putrequest("POST", PATH)
            connection.putheader("Content-Length", str(len(raw)))
            connection.putheader("Content-Type", "application/json")
            connection.putheader(IMAGES, "true")
            connection.putheader(IMAGES, "true")
            connection.endheaders(raw)
            response = connection.getresponse()
            self.assertEqual(response.status, 400, response.read())
        self.assertEqual(runtime.requests, [])

    def test_chat_still_accepts_an_image_without_the_systemone_header(self):
        runtime = self.serve(Plan([self.tokenizer.encode("red")]))
        url = "data:image/png;base64," + asset(RED)["data_base64"]
        reply = self.http.chat(messages=[image_message(url)], reasoning_effort="none")
        self.assertEqual(reply["choices"][0]["message"]["content"], "red")
        (request,) = runtime.requests
        self.prompt(request, RED)
        self.assertEqual(request.frame.score_tokens, ())
        self.assertNotIn("systemone_uploads", vars(self.http.app))


if __name__ == "__main__":
    unittest.main()
