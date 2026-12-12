"""install/suggested-models.tsv, the models the desktop app offers and shell
completion completes: its rows' format, and README.md's Models table, which
must list only its IDs."""

import collections
import json
import re
import tempfile
import unittest
from pathlib import Path

from install import models, upstream
from server import serve_options

REPO = Path(__file__).resolve().parents[3]


def suggested_rows():
    """Every line of the list but its # comments, split at tabs."""
    lines = (REPO / "install/suggested-models.tsv").read_text().splitlines()
    return [line.split("\t") for line in lines if not line.startswith("#")]


def readme_table():
    """The rows of the table under README.md's ## Models, header and rule
    left out, each split into its cells."""
    section = (REPO / "README.md").read_text().split("\n## Models\n", 1)[1]
    lines = [
        line
        for line in section.split("\n## ", 1)[0].splitlines()
        if line.startswith("|")
    ]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


def readme_models():
    """The backticked model IDs of the table under README.md's ## Models."""
    return [
        model
        for row in readme_table()
        for cell in row
        for model in re.findall(r"`([^`]+)`", cell)
    ]


class SuggestedModelsTests(unittest.TestCase):
    def test_rows_are_model_name_memory_size_and_about(self):
        rows = suggested_rows()
        self.assertTrue(rows)
        for row in rows:
            with self.subTest(row=row):
                self.assertEqual(len(row), 5)
                model, name, memory, size, about = row
                self.assertEqual(serve_options.parse_model_id(model), model)
                self.assertTrue(name)
                self.assertRegex(memory, r"^[1-9][0-9]*$")
                self.assertRegex(size, r"^[1-9][0-9]*$")
                self.assertTrue(about)
                self.assertFalse(about.endswith("."))
        counts = collections.Counter(row[0] for row in rows)
        self.assertEqual([model for model, count in counts.items() if count > 1], [])
        abouts = collections.defaultdict(set)
        for _, name, _, _, about in rows:
            abouts[name].add(about)
        self.assertEqual([name for name, about in abouts.items() if len(about) > 1], [])

    def test_readme_models_table_lists_only_suggested_models(self):
        suggested = {row[0] for row in suggested_rows()}
        models = readme_models()
        self.assertTrue(models)
        self.assertEqual([model for model in models if model not in suggested], [])

    def test_the_app_suggests_qwen4_as_a_gguf_on_every_mac(self):
        # mlx-community/Qwen4-35B-A3B-4bit, every linear layer 4-bit affine,
        # ran out of tokens with its thinking open in 72 of 108 runs where
        # unsloth's UD-Q4_K_M did in 49, and looped verbatim 7 times against
        # none (#1050). The app offers, per name, the variant meant for the
        # most memory a Mac has, the first listed among equals (Catalog.swift):
        # on every Mac that is a GGUF, while the MLX row keeps an installed
        # copy named and described as Qwen4-35B-A3B.
        qwen4 = [row for row in suggested_rows() if row[1] == "Qwen4-35B-A3B"]
        self.assertTrue(qwen4)
        for memory in sorted({int(row[2]) for row in qwen4}):
            with self.subTest(memory=memory):
                fitting = [row for row in qwen4 if int(row[2]) <= memory]
                most = max(int(row[2]) for row in fitting)
                offered = next(row[0] for row in fitting if int(row[2]) == most)
                self.assertIsNotNone(serve_options.split_model_id(offered)[1])

    def test_the_unsupported_model_error_names_each_model_the_readme_lists(self):
        # A user who read a model's name in the README finds it in the
        # engine's refusal of a model it does not serve.
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "config.json"
            config.write_text(json.dumps({"hidden_size": 5120}))
            with self.assertRaises(models.ModelError) as refused:
                upstream.check_model("mlx-affine", "none", config)
        supported = str(refused.exception).partition("; supported: ")[2]
        self.assertTrue(supported, refused.exception)
        # Each name the refusal or a README row gives, such as a family and
        # its fine-tune in "Qwen3.5-122B-A10B (including Ornith-1.5-122B)".
        name = re.compile(r"[^,() ][^,()]*[^,() ]")
        names = set(name.findall(supported))
        listed = [
            each
            for row in readme_table()
            for each in name.findall(row[0].replace("including ", ""))
        ]
        self.assertEqual([each for each in listed if each not in names], [])


if __name__ == "__main__":
    unittest.main()
