import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from dev.tools import draft_golden


class TargetTokensTests(unittest.TestCase):
    """The draft config's valid_vocab_size where it states it, else the target's, as the
    engine takes them."""

    def root(self, config: dict) -> Path:
        directory = Path(tempfile.mkdtemp())
        (directory / "config.json").write_text(json.dumps(config))
        return directory

    def test_a_stated_valid_vocab_size_is_taken(self):
        root = self.root(
            {"text_config": {"vocab_size": 201024, "unpadded_vocab_size": 200058}}
        )
        self.assertEqual(
            draft_golden.target_tokens(root, {"valid_vocab_size": 200058}), 200058
        )

    def test_an_absent_one_is_the_targets_unpadded_vocabulary(self):
        root = self.root(
            {"text_config": {"vocab_size": 201024, "unpadded_vocab_size": 200058}}
        )
        self.assertEqual(draft_golden.target_tokens(root, {}), 200058)
        self.assertEqual(
            draft_golden.target_tokens(root, {"valid_vocab_size": None}), 200058
        )

    def test_a_target_whose_rows_are_all_tokens_gives_its_vocabulary(self):
        root = self.root({"vocab_size": 248320})
        self.assertEqual(draft_golden.target_tokens(root, {}), 248320)

    def test_a_target_that_states_only_its_unpadded_vocabulary_gives_it(self):
        root = self.root({"text_config": {"unpadded_vocab_size": 200058}})
        self.assertEqual(draft_golden.target_tokens(root, {}), 200058)


def write_safetensors(path: Path, tensors: dict) -> None:
    """A safetensors file of int32 and float32 numpy arrays."""
    header, blobs, offset = {}, [], 0
    for name, value in tensors.items():
        value = np.ascontiguousarray(value)
        dtype = {"int32": "I32", "float32": "F32"}[value.dtype.name]
        blob = value.tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(value.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


class MainTests(unittest.TestCase):
    """Over a golden prompt of 12 tokens, through a teacher-logits that writes a given
    lattice."""

    VOCABULARY = 60
    CAP = 30.0
    MARGIN = 2.0
    P, C = draft_golden.POSITIONS, draft_golden.CANDIDATES

    def golden(self, directory: Path) -> dict:
        ids = np.stack([np.arange(p, p + self.C) for p in range(self.P)]).astype(
            np.int32
        )
        values = np.tile(np.linspace(8.0, 0.0, self.C, dtype=np.float32), (self.P, 1))
        top24 = np.stack([np.arange(p, p + 24) for p in range(self.P)]).astype(np.int32)
        top24_values = np.tile(
            np.linspace(8.0, -2.0, 24, dtype=np.float32), (self.P, 1)
        )
        proposals = ids[:, 0]
        tensors = {
            "tokens": np.arange(12, dtype=np.int32),
            "captures": np.zeros((12, 4), np.float32),
            "block_anchor_position": np.array([4], np.int32),
            "logits_topk_ids": ids[None],
            "logits_topk_values": values[None],
            "af4g64.logits_topk_values": values[None] + np.float32(0.25),
            "logits_top24_ids": top24[None],
            "logits_top24_values": top24_values[None],
            "selector_predecessor_ids": np.concatenate([[0], proposals[:-1]]).astype(
                np.int32
            )[None],
            "selector_capped": draft_golden.softcap(values, self.CAP).astype(
                np.float32
            )[None],
            "selector_margin": np.full((1, self.P), self.MARGIN, np.float32),
            "proposals": proposals[None],
        }
        write_safetensors(directory / "prompt.safetensors", tensors)
        return {
            "candidates": ids.ravel().tolist(),
            "unary": values.ravel().tolist(),
            "edges": [0.0] * (self.P * self.C * self.C),
        }

    def run_main(
        self, lattice: dict, *, prompts=("prompt",), golden_set=""
    ) -> tuple[int, str]:
        directory = Path(tempfile.mkdtemp())
        root, golden, work = (
            directory / "root",
            directory / "golden",
            directory / "work",
        )
        (root / "draft").mkdir(parents=True)
        golden.mkdir()
        (root / "config.json").write_text(
            json.dumps(
                {
                    "text_config": {
                        "vocab_size": 64,
                        "unpadded_vocab_size": self.VOCABULARY,
                    }
                }
            )
        )
        (root / "draft" / "config.json").write_text(
            json.dumps({"dflash_config": {"final_logit_softcapping": self.CAP}})
        )
        reference = self.golden(golden)
        if "short" in prompts:
            write_safetensors(
                golden / "short.safetensors",
                {
                    "tokens": np.arange(2, dtype=np.int32),
                    "captures": np.zeros((2, 4), np.float32),
                    "block_anchor_position": np.array([], dtype=np.int32),
                },
            )
        (golden / "manifest.json").write_text(
            json.dumps(
                {"prompts": {name: {"file": f"{name}.safetensors"} for name in prompts}}
            )
        )
        (directory / "lattice.json").write_text(json.dumps(lattice or reference))
        # teacher-logits METALLIB ROOT TOKENS OUT --window END:ROWS ...: writes OUT-END.draft.json.
        teacher = directory / "teacher-logits"
        teacher.write_text(
            f"#!{sys.executable}\n"
            "import sys, shutil\n"
            "end = sys.argv[sys.argv.index('--window') + 1].split(':')[0]\n"
            f"shutil.copy({str(directory / 'lattice.json')!r}, f'{{sys.argv[4]}}-{{end}}.draft.json')\n"
        )
        teacher.chmod(0o755)
        argv = [
            "draft_golden",
            "lib",
            str(root),
            str(golden),
            str(work),
            "--set",
            golden_set,
            "--teacher-logits",
            str(teacher),
        ]
        output = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
            status = draft_golden.main()
        return status, output.getvalue()

    def test_only_a_present_named_set_can_be_graded(self):
        status, output = self.run_main({}, golden_set="af4g46")
        self.assertEqual(status, 1, output)
        self.assertIn("no reference tensors for set 'af4g46'", output)

        status, output = self.run_main(
            {}, prompts=("short", "prompt"), golden_set="af4g64"
        )
        self.assertEqual(status, 0, output)
        self.assertIn("unary max |d| 0.250", output)

    def test_an_empty_manifest_has_no_blocks_to_grade(self):
        status, output = self.run_main({}, prompts=())
        self.assertEqual(status, 1, output)
        self.assertIn("no blocks to grade", output)

    def test_a_prompt_without_anchors_contributes_no_blocks(self):
        status, output = self.run_main({}, prompts=("short",))
        self.assertEqual(status, 1, output)
        self.assertIn("no blocks to grade", output)

        status, output = self.run_main({}, prompts=("short", "prompt"))
        self.assertEqual(status, 0, output)
        self.assertIn("prompt block 0", output)

    def test_a_null_softcap_grades_the_uncapped_scores(self):
        with mock.patch.object(self, "CAP", None):
            status, output = self.run_main({})
        self.assertEqual(status, 0, output)
        self.assertIn("draft golden: passed", output)

    def test_the_reference_lattice_passes(self):
        status, output = self.run_main({})
        self.assertEqual(status, 0, output)
        self.assertIn("draft golden: passed", output)
        self.assertIn("unary max |d| 0.000", output)

    def test_nonfinite_draft_scores_fail_even_when_the_proposal_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            for field in ("unary", "edges"):
                with self.subTest(field=field):
                    lattice = self.golden(Path(directory))
                    lattice[field][0] = float("nan")
                    status, output = self.run_main(lattice)
                    self.assertEqual(status, 1, output)
                    self.assertIn("non-finite", output)

    def test_softcap_cannot_hide_an_infinite_edge_after_the_anchor(self):
        with mock.patch.object(self, "CAP", 1.0):
            with tempfile.TemporaryDirectory() as directory:
                lattice = self.golden(Path(directory))
            # The next position's winning score already rounds to the cap within tolerance.
            lattice["edges"][self.C * self.C] = float("inf")
            status, output = self.run_main(lattice)
        self.assertEqual(status, 1, output)
        self.assertIn("non-finite edges", output)

    def test_the_anchor_has_only_one_predecessor(self):
        with tempfile.TemporaryDirectory() as directory:
            lattice = self.golden(Path(directory))
        lattice["edges"][self.C] = float("nan")
        status, output = self.run_main(lattice)
        self.assertEqual(status, 0, output)

    def test_nonfinite_reference_margin_cannot_skip_a_proposal(self):
        with mock.patch.object(self, "MARGIN", float("nan")):
            status, output = self.run_main({})
        self.assertEqual(status, 1, output)
        self.assertIn("non-finite", output)

    def test_a_close_candidate_at_the_cutoff_must_still_be_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            lattice = self.golden(Path(directory))
        lattice["candidates"][-1] += 1
        status, output = self.run_main(lattice)
        self.assertEqual(status, 0, output)

        lattice["candidates"][-1] = lattice["candidates"][-2]
        lattice["unary"][-1] = lattice["unary"][-2]
        status, output = self.run_main(lattice)
        self.assertEqual(status, 1, output)
        self.assertIn("position 6: repeated candidate", output)

    def test_a_candidate_past_the_targets_vocabulary_fails(self):
        lattice = self.golden(Path(tempfile.mkdtemp()))
        lattice["candidates"][-1] = self.VOCABULARY
        status, output = self.run_main(lattice)
        self.assertEqual(status, 1, output)
        self.assertIn("a candidate past the head's tokens", output)


if __name__ == "__main__":
    unittest.main()
