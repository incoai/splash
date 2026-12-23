import contextlib
import importlib.util
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dev.tools import organ_train

WIDTH, VOCABULARY, RIGHT, WRONG = 32, 40, 5, 6
HAS_MLX = importlib.util.find_spec("mlx") is not None


def example(**changes):
    base = {"id": "a", "split": "train", "tokens": [1, 2, 5, 3], "at": 1, "right": 5, "wrong": 6}
    return {**base, **changes}


def synthetic_rows(seed=0, count=60, length=24):
    """Prompts whose deciding row carries one direction no other row does,
    over a head that writes WRONG there."""
    random = np.random.default_rng(seed)
    head = random.normal(size=(VOCABULARY, WIDTH)).astype(np.float32)
    mark = random.normal(size=WIDTH).astype(np.float32) * 3
    rows = []
    for number in range(count):
        at = int(random.integers(1, length - 1))
        tokens = random.integers(7, VOCABULARY, length)
        tokens[at + 1] = RIGHT
        hidden = random.normal(size=(length, WIDTH)).astype(np.float32)
        hidden[at] = mark + head[WRONG] * 2 + random.normal(size=WIDTH) * 0.1
        split = "held" if number % 3 == 0 else "train"
        item = example(id=str(number), split=split, tokens=tokens.tolist(), at=at, first=0)
        rows.append(organ_train.window(item, hidden))
    return rows, head


class OrganTrainTest(unittest.TestCase):
    def read(self, *examples):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "examples.jsonl"
            path.write_text("".join(json.dumps(one) + "\n" for one in examples))
            return organ_train.read_examples(path)

    def test_examples_are_checked(self):
        self.assertEqual(self.read(example())[0]["first"], 0)
        for changes, message in (
            ({"at": 2}, "right token"),
            ({"at": 3}, "right token"),
            ({"wrong": 5}, "same token"),
            ({"split": "test"}, "split"),
            ({"first": 2}, "first"),
            ({"id": "../a"}, "file name"),
        ):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, message):
                self.read(example(**changes))
        with self.assertRaisesRegex(ValueError, "file name"):
            self.read(example(), example())

    def test_a_window_keeps_each_rows_tokens(self):
        row = organ_train.window(example(first=1), np.zeros((3, WIDTH), np.float32))
        self.assertEqual(row["tokens"].tolist(), [2, 5, 3])
        self.assertEqual(row["next"].tolist(), [5, 3, -1])
        self.assertEqual(row["next"][row["at"]], row["right"])
        with self.assertRaisesRegex(ValueError, "rows"):
            organ_train.window(example(first=1), np.zeros((4, WIDTH), np.float32))

    def test_the_verdict_names_each_bound(self):
        held = {"decisions": 9, "fired": 0.0, "changed": 0.0, "harmed": 0.0, "base_pair": 0.1, "organ_pair": 0.5}
        self.assertEqual(organ_train.verdict(held), [])
        for name, value in (("fired", 0.03), ("changed", 0.003), ("harmed", 0.006), ("organ_pair", 0.1)):
            self.assertEqual(len(organ_train.verdict({**held, name: value})), 1, name)
        self.assertEqual(organ_train.verdict({**held, "decisions": 0}), ["no held-out example"])

    @unittest.skipUnless(HAS_MLX, "needs mlx")
    def test_it_learns_the_decision_and_leaves_the_rest(self):
        import mlx.core as mx

        rows, weight = synthetic_rows()
        head = organ_train.Head(mx.array(weight))
        for flags in ([], ["--token-gate"]):
            args = organ_train.parse(
                ["train", "x", "--shards", "x", "--model", "x", "--out", "x", *flags]
            )
            with contextlib.redirect_stdout(io.StringIO()):
                organ = organ_train.fit(rows, head, args)
            held = organ_train.measure(rows, organ, head, "held")
            self.assertEqual(held["base_pair"], 0)
            self.assertGreaterEqual(held["organ_pair"], 0.9, flags)
            self.assertEqual(organ_train.verdict(held), [], flags)
            self.assertEqual(organ["A"].shape, (WIDTH, 4))
            self.assertEqual(organ["B"].shape, (4, WIDTH))
            self.assertEqual("E_vocab" in organ, bool(flags))

    @unittest.skipUnless(HAS_MLX, "needs mlx")
    def test_a_closed_gate_leaves_rows_bit_for_bit(self):
        import mlx.core as mx

        hidden = mx.array(np.random.default_rng(1).normal(size=(8, WIDTH)).astype(np.float32))
        organ = {"A": mx.zeros((WIDTH, 2)), "b": mx.array([-1.0, -1.0]), "B": mx.ones((2, WIDTH))}
        tokens = mx.zeros((8,), mx.int32)
        self.assertTrue(mx.array_equal(organ_train.apply(organ, hidden, tokens), hidden).item())
        organ["E_vocab"] = mx.array([[3.0, 0.0]] + [[0.0, 0.0]] * 3)
        self.assertTrue(mx.all(organ_train.scores(organ, hidden, tokens)[:, 0] > 0).item())


if __name__ == "__main__":
    unittest.main()
