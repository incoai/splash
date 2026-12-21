"""The tokenizer of an installation's folder as the server loads it
(server/tokenization.py load_tokenizer): the folder's own pre-tokenizer,
whatever transformers makes of the configuration beside it."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoTokenizer

from dev.tests import installer_fixtures
from install import gguf
from server import chat_templates
from server.chat_format import QWEN
from server.tokenization import load_tokenizer


def pre_tokenizer(tokenizer):
    """A loaded tokenizer's pre-tokenizer, as its tokenizer.json states one."""
    return json.loads(tokenizer.backend_tokenizer.to_str())["pre_tokenizer"]


class TokenizerLoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """A GGUF installation's tokenizer folder, as the installer derives
        it from a header of Qwen's vocabulary size: the tokenizer's files
        and the configuration, which states no transformers_version."""
        cls.scratch = tempfile.TemporaryDirectory(prefix="splash-test-tokenizer-")
        cls.addClassCleanup(cls.scratch.cleanup)
        root = Path(cls.scratch.name)
        target = root / "target.gguf"
        installer_fixtures.write_gguf(target, installer_fixtures.fixture(native=True))
        cls.folder = root / "tokenizer"
        cls.folder.mkdir()
        for name, data in gguf.derived_files(target).items():
            (cls.folder / Path(name).name).write_bytes(data)
        cls.derived = json.loads((cls.folder / "tokenizer.json").read_text())[
            "pre_tokenizer"
        ]

    def test_a_derived_folder_loads_with_its_own_pre_tokenizer_and_no_warning(self):
        config = json.loads((self.folder / "config.json").read_text())
        self.assertNotIn("transformers_version", config)
        with self.assertNoLogs("transformers", level="WARNING"):
            tokenizer = load_tokenizer(self.folder)
        # More tokens than transformers looks for a Mistral tokenizer above.
        self.assertGreater(len(tokenizer), 100_000)
        self.assertEqual(pre_tokenizer(tokenizer), self.derived)
        self.assertEqual(self.derived["pretokenizers"][0]["type"], "Split")

    def test_the_load_keeps_transformers_from_repairing_the_folder_s_pattern(self):
        # transformers takes such a folder for a Mistral tokenizer's. Left
        # unsaid, it warns that the tokenizer wants its repair and changes
        # nothing; asked, it sets Mistral's pattern in place of the folder's.
        options = {"local_files_only": True, "trust_remote_code": False}
        with self.assertLogs("transformers", level="WARNING") as logs:
            unsaid = AutoTokenizer.from_pretrained(self.folder, **options)
        self.assertTrue(any("fix_mistral_regex" in line for line in logs.output))
        self.assertEqual(pre_tokenizer(unsaid), self.derived)
        repaired = AutoTokenizer.from_pretrained(
            self.folder, **options, fix_mistral_regex=True
        )
        self.assertNotEqual(pre_tokenizer(repaired), self.derived)

        def split(tokenizer):
            pieces = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
            return [piece for piece, _ in pieces("camelCase")]

        # Qwen's pattern keeps a word whole, and Mistral's splits it where
        # its case changes.
        self.assertEqual(split(load_tokenizer(self.folder)), ["camelCase"])
        self.assertEqual(split(unsaid), ["camelCase"])
        self.assertEqual(split(repaired), ["camel", "Case"])

    def test_the_reasoning_report_loads_the_folder_the_same_way(self):
        # Its stand-in for the vocabulary holds no token: the load says the
        # same of a tokenizer transformers would not look at.
        with self.assertNoLogs("transformers", level="WARNING"):
            report = chat_templates.tokenizer_reasoning(self.folder, QWEN)
        self.assertEqual(set(report), {"thinks", "efforts", "default"})


if __name__ == "__main__":
    unittest.main()
