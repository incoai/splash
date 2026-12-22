"""The Flint reference's reading of a GGUF's header."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf

from dev.tests import fixture_files
from dev.tools import flint_reference as reference

# unsloth/flint-GGUF's flint-UD-Q4_K_XL.gguf header, which the installer's
# tests read too (test_gguf_flint).
METADATA = (
    Path(__file__).resolve().parents[1]
    / "fixtures/model-configs/flint/gguf-metadata.json"
)
F32 = gguf.GGMLQuantizationType.F32


class LayoutTest(unittest.TestCase):
    def test_a_router_bias_as_llama_cpp_names_it_is_refused(self):
        # The forward pass routes by the router's logits alone, so a router
        # with a correction bias is not the model it computes. llama.cpp's
        # converter writes that bias as gguf-py names it.
        bias = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.FFN_EXP_PROBS_B].format(bid=2)
        values = json.loads(METADATA.read_text())
        head = ("output.weight", [2, 3], F32, bytes(4 * 6))
        with TemporaryDirectory() as directory:
            plain = fixture_files.write_gguf(
                Path(directory) / "plain.gguf", values, [head]
            )
            self.assertEqual(reference.FlintModel(plain).layout.layers, 49)
            biased = fixture_files.write_gguf(
                Path(directory) / "biased.gguf",
                values,
                [head, (f"{bias}.bias", [256], F32, bytes(4 * 256))],
            )
            with self.assertRaisesRegex(ValueError, "router has no expert bias"):
                reference.FlintModel(biased)


if __name__ == "__main__":
    unittest.main()
