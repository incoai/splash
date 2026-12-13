from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from runtime.clef.checkpoint import _NgramRows
from runtime.clef.head import _encode


class _TinyTokenizer:
    def tokenize_segment(self, text, allow_special=True):
        return [ord(character) + 1 for character in text]


def _decode(ids, span):
    return "".join(chr(token - 1) for token in ids[span])


def _spec(kind, instructions, labels, descriptions):
    return SimpleNamespace(
        kind=kind, instructions=instructions, labels=labels, descriptions=descriptions
    )


class NgramRowsTest(unittest.TestCase):
    def test_repeated_ids_at_shard_boundaries_match_the_full_table(self):
        weight = torch.arange(36, dtype=torch.float32).reshape(12, 3)
        module = _NgramRows(nn.Embedding(12, 3), 3)
        for index in range(3):
            shard = module.get_submodule(f"shard_{index}")
            shard.weight = nn.Parameter(
                weight[index * 4 : (index + 1) * 4].detach().clone()
            )

        ids = torch.tensor(
            [[0, 3, 4, 7, 8, 11, 0, 4, 11], [11, 8, 7, 4, 3, 0, 3, 8, 4]]
        )
        result = module(ids)

        self.assertEqual(tuple(result.shape), (2, 9, 3))
        torch.testing.assert_close(result, weight[ids])
        self.assertTrue(torch.equal(result[0, 0], result[0, 6]))
        self.assertTrue(torch.equal(result[0, 4], result[1, 1]))
        self.assertTrue(torch.equal(result[0, 5], result[1, 0]))

    def test_table_must_split_into_equal_shards(self):
        with self.assertRaisesRegex(ValueError, "does not split into equal shards"):
            _NgramRows(nn.Embedding(10, 2), 3)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            _NgramRows(nn.Embedding(12, 2), 0)


class EncodeTest(unittest.TestCase):
    def setUp(self):
        self.tok = _TinyTokenizer()

    def encode(self, specs, questions=None, limit=100000):
        body = {"state": {"note": "日本語 state"}, "questions": questions or {}}
        return _encode(self.tok, body, specs, limit)

    def test_choice_options_are_sorted_lexically_with_their_descriptions(self):
        spec = _spec(
            "choice",
            "Pick one.",
            ["banana", "apple", "cherry"],
            ["yellow", "red", "dark"],
        )
        ids, questions, options, labels = self.encode([("field", spec)])

        self.assertEqual(labels, [["apple", "banana", "cherry"]])
        self.assertEqual(_decode(ids, questions[0]), "Pick one.")
        rendered = [json.loads(_decode(ids, span)) for span in options]
        self.assertEqual(
            rendered,
            [
                {"description": "red", "option_id": "apple"},
                {"description": "yellow", "option_id": "banana"},
                {"description": "dark", "option_id": "cherry"},
            ],
        )
        spans = [(span.start, span.stop) for span in options]
        self.assertEqual(spans, sorted(spans))
        for (_, stop), (start, _) in zip(spans, spans[1:]):
            self.assertLessEqual(stop, start)

    def test_score_options_keep_their_given_order(self):
        spec = _spec("score", "Rate it.", ["low", "high"], ["0", "1"])
        _, _, options, labels = self.encode([("rating", spec)])

        self.assertEqual(labels, [["low", "high"]])
        self.assertEqual(len(options), 2)

    def test_unicode_options_sort_by_code_point_and_stay_unescaped(self):
        spec = _spec(
            "choice",
            "選んでください",
            ["éclair", "zebra", "apple", "日本"],
            ["crème brûlée", "stripes", "fruit", "grape 🍇"],
        )
        ids, questions, options, labels = self.encode([("食べ物", spec)])

        self.assertEqual(labels, [["apple", "zebra", "éclair", "日本"]])
        self.assertEqual(_decode(ids, questions[0]), "選んでください")
        rendered = [_decode(ids, span) for span in options]
        for text in rendered:
            self.assertNotIn("\\u", text)
        self.assertEqual(
            [json.loads(text) for text in rendered],
            [
                {"description": "fruit", "option_id": "apple"},
                {"description": "stripes", "option_id": "zebra"},
                {"description": "crème brûlée", "option_id": "éclair"},
                {"description": "grape 🍇", "option_id": "日本"},
            ],
        )
        self.assertEqual(options[-1].stop - options[-1].start, len(rendered[-1]))

    def test_noul_options_are_true_then_false_with_criteria_descriptions(self):
        specs = [
            ("proposition", _spec("noul", "Is it true?", ["ignored"], ["ignored"])),
            ("other", _spec("noul", "Is the other true?", ["ignored"], ["ignored"])),
        ]
        questions = {
            "proposition": {"criteria": {"true": "是真的", "false": "不是真的"}},
            "other": {},
        }
        ids, _, options, labels = self.encode(specs, questions)

        self.assertEqual(labels, [["true", "false"], ["true", "false"]])
        rendered = [json.loads(_decode(ids, span)) for span in options]
        self.assertEqual(
            rendered,
            [
                {"description": "是真的", "option_id": "true"},
                {"description": "不是真的", "option_id": "false"},
                {
                    "description": "The proposition is true or the answer is yes.",
                    "option_id": "true",
                },
                {
                    "description": "The proposition is false or the answer is no.",
                    "option_id": "false",
                },
            ],
        )

    def test_prompt_at_the_limit_passes_and_one_token_over_raises(self):
        spec = _spec("choice", "Pick one.", ["a", "b"], ["first", "second"])
        specs = [("field", spec)]
        ids, _, _, _ = self.encode(specs)

        exact_ids, _, _, _ = self.encode(specs, limit=len(ids))
        self.assertEqual(exact_ids, ids)
        with self.assertRaisesRegex(ValueError, f"exceeds {len(ids) - 1} tokens"):
            self.encode(specs, limit=len(ids) - 1)
        with self.assertRaisesRegex(ValueError, "exceeds 10 tokens"):
            self.encode(specs, limit=10)


if __name__ == "__main__":
    unittest.main()
