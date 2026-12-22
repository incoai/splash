import concurrent.futures
import gc
import json
import unittest
from unittest import mock

from dev.tests.server_fixtures import (
    FOREVER,
    CharTokenizer,
    FakeRuntime,
    HarnessTestCase,
    Plan,
    make_frontend,
    png_data_url,
    stays_connected,
)
from server.chat_format import QWEN
from server.dialects import scoring
from server.errors import APIError


class VisionScoreTokenizer(CharTokenizer):
    """Character answer slots and one image-pad token per canonical part."""

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        rendered = ""
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    QWEN.image_pad if part["type"] == "image_url" else part["text"]
                    for part in content
                )
            rendered += f"<|im_start|>{message['role']}\n{content}<|im_end|>\n"
        if kwargs.get("add_generation_prompt"):
            rendered += "<|im_start|>assistant\n"
        return rendered if kwargs.get("tokenize") is False else self.encode(rendered)

    def encode(self, text, **kwargs):
        return super().encode(text.replace(QWEN.image_pad, "\ue000"), **kwargs)

    def convert_tokens_to_ids(self, token):
        return (
            0xE000 if token == QWEN.image_pad else super().convert_tokens_to_ids(token)
        )


def body(images=None, *, singleton=False, count=1):
    result = {
        "model": "test-model",
        "state": {"context": "What color is the picture?"},
        "questions": {
            str(index): {
                "type": "choice",
                "criteria": {"red": None} if singleton else {"red": None, "blue": None},
            }
            for index in range(count)
        },
    }
    if images is not None:
        result["images"] = images
    return result


def prepare(app, request):
    return scoring.prepare_systemone(
        app, request, deadline=FOREVER, disconnected=stays_connected
    )


class SystemOneImageTests(HarnessTestCase):
    def app(self, *, context=8192, **kwargs):
        return make_frontend(
            VisionScoreTokenizer(),
            None,
            "test-model",
            context,
            10,
            2,
            vision=kwargs.pop("vision", True),
            **kwargs,
        )

    def test_images_reach_every_score_job_with_shared_lazy_pixels(self):
        url = png_data_url()
        app = self.app()
        jobs = [entry[2] for entry in prepare(app, body([url], count=2))]
        self.assertIs(jobs[0].pixel_provider, jobs[1].pixel_provider)
        for job in jobs:
            self.assertEqual(len(job.image_spans), 1)
            self.assertEqual(job.max_new_tokens, 0)
            self.assertEqual(len(job.score_tokens), 2)
            self.assertEqual(job.image_source_bytes, len(url))
            self.assertEqual(len(job.pixel_provider(0)), job.image_spans[0].pixel_bytes)
            self.assertGreater(len(job.prompt_tokens), job.image_spans[0].tokens)

    def test_image_identity_changes_without_changing_answer_slots(self):
        app = self.app()
        red, blue = png_data_url(), png_data_url((0, 0, 255))
        first, repeated, different = [
            prepare(app, body([url]))[0][2] for url in (red, red, blue)
        ]
        self.assertEqual(first.image_spans, repeated.image_spans)
        self.assertNotEqual(first.image_spans, different.image_spans)
        self.assertEqual(first.score_tokens, different.score_tokens)

    def test_empty_images_preserve_text_only_input(self):
        app = self.app()
        first, empty = (prepare(app, request)[0][2] for request in (body(), body([])))
        self.assertEqual(first.prompt_tokens, empty.prompt_tokens)
        self.assertEqual(first.score_tokens, empty.score_tokens)
        self.assertEqual(empty.image_spans, ())
        self.assertIsNone(empty.pixel_provider)

    def test_multiple_images_preserve_order_and_pixel_indices_for_every_question(self):
        app = self.app()
        colors = ((200, 30, 30), (0, 0, 255))
        urls = [png_data_url(color) for color in colors]
        forward = [entry[2] for entry in prepare(app, body(urls, count=2))]
        reverse = [entry[2] for entry in prepare(app, body(urls[::-1], count=2))]
        identities = [
            (span.digest_lo, span.digest_hi) for span in forward[0].image_spans
        ]
        self.assertEqual(len(identities), 2)
        self.assertNotEqual(identities[0], identities[1])
        for jobs, expected_colors, expected_ids in (
            (forward, colors, identities),
            (reverse, colors[::-1], identities[::-1]),
        ):
            for job in jobs:
                self.assertEqual(len(job.image_spans), 2)
                self.assertLess(job.image_spans[0].offset, job.image_spans[1].offset)
                self.assertEqual(
                    [(span.digest_lo, span.digest_hi) for span in job.image_spans],
                    expected_ids,
                )
                for index, color in enumerate(expected_colors):
                    pixels = job.pixel_provider(index)
                    self.assertEqual(pixels[:3], bytes(color))
                    self.assertEqual(len(pixels), job.image_spans[index].pixel_bytes)

    def test_invalid_images_and_nonvision_fail_even_for_singletons(self):
        for urls in (
            "not-a-list",
            [12],
            ["https://example.com/image.png"],
            ["data:image/png;base64,!!!"],
            [png_data_url()] * 1025,
        ):
            with self.subTest(images=str(urls)[:50]):
                with self.assertRaises(APIError):
                    prepare(self.app(), body(urls, singleton=True))
        with self.assertRaisesRegex(APIError, "without vision"):
            prepare(self.app(vision=False), body([png_data_url()], singleton=True))
        self.assertIsNone(
            prepare(self.app(), body([png_data_url()], singleton=True))[0][2]
        )

    def test_expanded_image_tokens_enforce_context_and_batch_budget(self):
        app = self.app()
        request = body([png_data_url()])
        size = len(prepare(app, request)[0][2].prompt_tokens)
        app = self.app(context=size)
        self.assertEqual(len(prepare(app, request)[0][2].prompt_tokens), size)
        app = self.app(context=size - 1)
        with self.assertRaises(APIError):
            prepare(app, request)
        app = self.app(context=size)
        with mock.patch.object(scoring, "MAX_SYSTEMONE_TOTAL_TOKENS", 2 * size - 1):
            with self.assertRaises(APIError):
                prepare(app, body([png_data_url()], count=2))

    def test_http_cancelled_scoring_keeps_inflight_image_sources_charged(self):
        blocked = Plan(block=True, logits=(1.0, 0.0))
        runtime = FakeRuntime(blocked)
        harness = self.harness(
            runtime, tokenizer=VisionScoreTokenizer(), max_context=8192, timeout=0.1
        )
        url = png_data_url()
        status, _, payload = harness.request(
            "POST", "/v1/systemone", body([url], count=2)
        )
        self.assertEqual(status, 504, payload)
        self.assertEqual(len(runtime.requests), 1)
        self.assertEqual(runtime.cancel_count, 1)
        provider = runtime.requests[0].pixel_provider
        self.assertGreater(harness.server.request_bodies.stats()["active"], len(url))
        runtime.requests.clear()
        runtime.calls.clear()
        gc.collect()
        self.assertEqual(harness.server.request_bodies.stats()["active"], len(url))
        del provider
        gc.collect()
        self.assertEqual(harness.server.request_bodies.stats()["active"], 0)

    def test_http_image_scores_generate_nothing_and_retain_sources_until_release(self):
        runtime = FakeRuntime(Plan(logits=(2.0, 0.0)), Plan(logits=(0.0, 2.0)))
        harness = self.harness(
            runtime, tokenizer=VisionScoreTokenizer(), max_context=8192
        )
        url = png_data_url()
        status, _, payload = harness.request(
            "POST", "/v1/systemone", body([url], count=2)
        )
        self.assertEqual(status, 200, payload)
        result = json.loads(payload)
        self.assertEqual(result["usage"]["output_tokens"], 0)
        self.assertEqual(len(result["answers"]), 2)
        self.assertGreater(result["answers"]["0"]["probabilities"]["red"], 0.5)
        self.assertGreater(result["answers"]["1"]["probabilities"]["blue"], 0.5)
        # Fake callbacks still hold the owner job and its body. Dropping them
        # leaves only the shared source charge with an in-flight provider.
        self.assertGreater(harness.server.request_bodies.stats()["active"], len(url))
        provider = runtime.requests[0].pixel_provider
        runtime.requests.clear()
        runtime.calls.clear()
        gc.collect()
        self.assertEqual(harness.server.request_bodies.stats()["active"], len(url))
        del provider
        gc.collect()
        self.assertEqual(harness.server.request_bodies.stats()["active"], 0)

    def test_http_scoring_keeps_the_full_body_charged_while_inference_blocks(self):
        blocked = Plan(block=True, logits=(1.0, 0.0))
        runtime = FakeRuntime(blocked, Plan(logits=(1.0, 0.0)))
        harness = self.harness(
            runtime, tokenizer=VisionScoreTokenizer(), max_context=131072, timeout=10
        )
        request = body([png_data_url()], count=2)
        request["state"] = "x" * 100_000
        body_bytes = len(json.dumps(request, separators=(",", ":")).encode())
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            response = executor.submit(
                harness.request, "POST", "/v1/systemone", request
            )
            try:
                self.assertTrue(blocked.started.wait(5))
                self.assertGreaterEqual(
                    harness.server.request_bodies.stats()["active"], body_bytes
                )
            finally:
                blocked.release.set()
            status, _, payload = response.result(timeout=5)
        self.assertEqual(status, 200, payload)


if __name__ == "__main__":
    unittest.main()
