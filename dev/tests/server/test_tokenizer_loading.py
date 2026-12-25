"""An installation's tokenizer as the server loads it: with the folder's own
pre-tokenizer."""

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
        """A GGUF installation's folder, whose configuration states no
        transformers_version."""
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
        # transformers takes it for a Mistral tokenizer's: asked, it sets Mistral's
        # pattern.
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

    def test_a_folder_without_tokenizer_config_loads_from_tokenizer_json(self):
        with tempfile.TemporaryDirectory(prefix="splash-test-no-tokcfg-") as tmp:
            folder = Path(tmp)
            tok_data = json.loads((self.folder / "tokenizer.json").read_text())
            eos = tok_data["added_tokens"][0]
            (folder / "tokenizer.json").write_text(json.dumps(tok_data))
            (folder / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "neutrino2",
                        "max_position_embeddings": 262144,
                        "eos_token_id": eos["id"],
                    }
                )
            )
            (folder / "chat_template.jinja").write_text("{{ messages }}")

            with self.assertNoLogs("transformers", level="WARNING"):
                tokenizer = load_tokenizer(folder)

            self.assertEqual(pre_tokenizer(tokenizer), self.derived)
            self.assertEqual(tokenizer.chat_template, "{{ messages }}")
            self.assertEqual(tokenizer.model_max_length, 262144)
            self.assertEqual(tokenizer.eos_token, eos["content"])


if __name__ == "__main__":
    unittest.main()
