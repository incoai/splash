import unittest
from array import array
from unittest import mock

from dev.tests.server_fixtures import FOREVER, ImagePadTokenizer, make_frontend
from server import protocol as wire
from server.errors import ContextLengthError
from server.images import PreparedImage


class ImageScoreJobTests(unittest.TestCase):
    def test_scoring_can_fill_the_context_while_chat_leaves_one_token(self):
        app = make_frontend(ImagePadTokenizer(), max_context=4, vision=True)
        image = PreparedImage(2, 4, b"", 7, 8)
        prompt = [101, 50, 102]
        with self.assertRaisesRegex(ContextLengthError, "4 tokens > 3"):
            app._expand_image_pads(prompt, [image], [1])
        with self.assertRaisesRegex(ContextLengthError, "5 tokens > 4"):
            app._expand_image_pads(prompt + [103], [image], [1], output_reserve=0)
        tokens, spans, _ = app._expand_image_pads(
            prompt, [image], [1], output_reserve=0
        )
        provider = mock.Mock(return_value=bytes(spans[0].pixel_bytes))
        job = app.score_job(
            tokens,
            [65, 66],
            FOREVER,
            wire.RequestPriority.FOREGROUND,
            42,
            image_spans=spans,
            pixel_provider=provider,
            image_source_bytes=300,
        )
        self.assertEqual(job.prompt_tokens, array("I", [101, 50, 50, 102]))
        self.assertEqual(job.image_spans, (wire.ImageSpan(1, 2, 2, 4, 7, 8),))
        self.assertEqual(job.image_source_bytes, 300)
        provider.assert_not_called()
        self.assertEqual(job.pixel_provider(0), provider.return_value)
        provider.assert_called_once_with(0)
        self.assertEqual(job.score_tokens, (65, 66))
        self.assertEqual(job.max_new_tokens, 0)
        self.assertEqual(job.sampling, wire.SamplingParameters())
        self.assertIsNone(job.constraint)
        self.assertIsNone(job.thinking_token_budget)
        self.assertEqual(job.priority, wire.RequestPriority.FOREGROUND)
        self.assertEqual(job.cache_salt, 42)

    def test_text_scoring_needs_no_image_sources(self):
        app = make_frontend(ImagePadTokenizer())
        prompt = array("I", [101, 102])
        job = app.score_job(prompt, [65, 66], FOREVER, wire.RequestPriority.NORMAL, 0)
        self.assertEqual(job.prompt_tokens, prompt)
        self.assertEqual(job.score_tokens, (65, 66))
        self.assertEqual(job.max_new_tokens, 0)
        self.assertEqual(job.image_spans, ())
        self.assertIsNone(job.pixel_provider)
        self.assertEqual(job.image_source_bytes, 0)


if __name__ == "__main__":
    unittest.main()
