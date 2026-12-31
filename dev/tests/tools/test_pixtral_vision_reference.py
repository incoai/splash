"""The Pixtral vision reference against a float64 forward written a patch and a pair at a
time, over the same random tower as an mmproj and as MLX's checkpoint."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dev.tests import fixture_files
from dev.tools import vision_reference as reference

F32, BF16 = 0, 30
DEPTH, HIDDEN, HEADS, WIDE, OUTPUT = 2, 32, 2, 48, 40
DIM = HIDDEN // HEADS
TOWER = reference.PixtralTower(DEPTH, HEADS, 14, 2)
BLOCK = {
    "ln1": (HIDDEN,),
    "attn_q": (HIDDEN, HIDDEN),
    "attn_k": (HIDDEN, HIDDEN),
    "attn_v": (HIDDEN, HIDDEN),
    "attn_out": (HIDDEN, HIDDEN),
    "ln2": (HIDDEN,),
    "ffn_gate": (WIDE, HIDDEN),
    "ffn_up": (WIDE, HIDDEN),
    "ffn_down": (HIDDEN, WIDE),
}


def random_tower():
    """Each module's values, all bf16, a q or k head's rotation pairs in adjacent rows."""
    rng = np.random.default_rng(3)
    shapes = {
        "v.patch_embd": (HIDDEN, 3, 14, 14),
        "v.pre_ln": (HIDDEN,),
        "mm.input_norm": (HIDDEN,),
        "mm.patch_merger": (HIDDEN, 4 * HIDDEN),
        "mm.1": (OUTPUT, HIDDEN),
        "mm.2": (OUTPUT, OUTPUT),
    }
    for block in range(DEPTH):
        shapes |= {f"v.blk.{block}.{name}": shape for name, shape in BLOCK.items()}
    return {
        name: reference.bf16(rng.normal(size=shape) / math.sqrt(math.prod(shape[1:])))
        for name, shape in shapes.items()
    }


def words(values):
    return (values.view(np.uint32) >> 16).astype("<u2").tobytes()


def write_mmproj(path, tower):
    tensors = []
    for name, values in tower.items():
        shape = list(values.shape[::-1])
        kind, raw = (F32, values.tobytes()) if len(shape) == 1 else (BF16, None)
        tensors.append((name + ".weight", shape, kind, raw or words(values)))
    header = {"general.architecture": "clip", "clip.projector_type": "pixtral"}
    fixture_files.write_gguf(path, header, tensors)


def write_checkpoint(path, tower):
    tensors = {}
    for name, values in tower.items():
        module = reference.PIXTRAL_MODULES.get(name)
        if module is None:
            _, _, block, part = name.split(".")
            module = f"vision_tower.transformer.layers.{block}."
            module += reference.PIXTRAL_BLOCK_MODULES[part]
        if name.endswith((".attn_q", ".attn_k")):
            values = reference.half_split(values, HEADS)
        if name == "v.patch_embd":
            values = np.ascontiguousarray(values.transpose(0, 2, 3, 1))
        shape = list(values.shape)
        tensors[module + ".weight"] = (shape, "BF16", words(values))
    fixture_files.write_safetensors(path, tensors)


def forward(tower, pixels):
    """As Mistral's fork runs it, in float64."""
    w = {name: values.astype(np.float64) for name, values in tower.items()}
    rows, columns = pixels.shape[0] // 14, pixels.shape[1] // 14
    places = [(row, column) for row in range(rows) for column in range(columns)]

    def rms(x, name):
        return x / math.sqrt(np.mean(x * x) + 1e-5) * w[name]

    def turned(x, place):
        x = x.copy()
        for head in range(HEADS):
            for pair in range(DIM // 2):
                # The first half by the row, the second by the column, whose frequencies
                # alternate.
                axis = int(pair >= DIM // 4)
                step = 2 * (pair - axis * DIM // 4) + axis
                angle = place[axis] * 10000 ** (-2 * step / DIM)
                at = head * DIM + 2 * pair
                a, b = x[at : at + 2]
                x[at] = a * math.cos(angle) - b * math.sin(angle)
                x[at + 1] = a * math.sin(angle) + b * math.cos(angle)
        return x

    x = []
    for row, column in places:
        patch = pixels[row * 14 : (row + 1) * 14, column * 14 : (column + 1) * 14] / 255
        patch = (patch - reference.PIXTRAL_MEAN) / reference.PIXTRAL_STD
        x.append(rms(np.einsum("ocyx,yxc->o", w["v.patch_embd"], patch), "v.pre_ln"))
    for block in range(DEPTH):
        name = f"v.blk.{block}."
        normed = [rms(row, name + "ln1") for row in x]
        q, k = (
            [turned(w[name + part] @ row, place) for row, place in zip(normed, places)]
            for part in ("attn_q", "attn_k")
        )
        v = [w[name + "attn_v"] @ row for row in normed]
        for at, query in enumerate(q):
            context = np.zeros(HIDDEN)
            for head in range(HEADS):
                part = slice(head * DIM, (head + 1) * DIM)
                scores = [
                    math.exp(query[part] @ key[part] / math.sqrt(DIM)) for key in k
                ]
                for score, value in zip(scores, v):
                    context[part] += score / sum(scores) * value[part]
            x[at] = x[at] + w[name + "attn_out"] @ context
        for at, row in enumerate(x):
            row = rms(row, name + "ln2")
            gate = w[name + "ffn_gate"] @ row
            gate = gate / (1 + np.exp(-gate))
            x[at] = x[at] + w[name + "ffn_down"] @ (gate * (w[name + "ffn_up"] @ row))
    x = [rms(row, "mm.input_norm") for row in x]
    result = []
    for top in range(0, rows, 2):
        for left in range(0, columns, 2):
            cells = [(top, left), (top, left + 1), (top + 1, left), (top + 1, left + 1)]
            four = [x[row * columns + column] for row, column in cells]
            merged = [four[s][c] for c in range(HIDDEN) for s in range(4)]
            hidden = w["mm.1"] @ (w["mm.patch_merger"] @ np.array(merged))
            cubic = hidden + 0.044715 * hidden**3
            hidden = 0.5 * hidden * (1 + np.tanh(math.sqrt(2 / math.pi) * cubic))
            result.append(w["mm.2"] @ hidden)
    return np.array(result)


class PixtralReferenceTests(unittest.TestCase):
    def test_both_sources_encode_as_the_reference_code_does(self):
        tower = random_tower()
        pixels = np.random.default_rng(5).integers(0, 256, (56, 84, 3), np.uint8)
        expected = forward(tower, pixels.astype(np.float64))
        with tempfile.TemporaryDirectory() as temporary:
            for source in ("mmproj", "checkpoint"):
                vision = Path(temporary) / source
                vision.mkdir()
                if source == "mmproj":
                    write_mmproj(vision / "mmproj.gguf", tower)
                else:
                    write_checkpoint(vision / "model.safetensors", tower)
                with self.subTest(source=source):
                    weights = reference.PixtralWeights(vision, HEADS)
                    actual = reference.encode_pixtral(TOWER, weights, pixels)
                    self.assertEqual(actual.shape, (6, OUTPUT))
                    np.testing.assert_allclose(actual, expected, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
