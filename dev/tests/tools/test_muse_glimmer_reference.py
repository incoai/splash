"""The Muse Glimmer reference forward against the model's definition.

A small Muse Glimmer is written here in the checkpoint's own terms and run in
float64 one row, one head and one key at a time, straight from the model's
definition: norm weights offset by 1, a scalar on the normed q, half-split
rotation. The GGUF the test writes of it holds those values as the model's
converter stores them (``1 + w``, the synthesized q and k norm weights, each
head's q and k rows moved to adjacent pairs), so that the reference's reading
of each of the file's conventions is tested too. None of the reference's own
arithmetic is used on this side.
"""

import contextlib
import io
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import gguf
import numpy as np

from dev.benchmarks import logit_compare
from dev.tests import fixture_files
from dev.tools import muse_glimmer_reference as reference

# The architecture scalars and the tensor table of
# meta-models/Muse-Glimmer-1.5-30B-GGUF's Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf.
FIXTURES = (
    Path(__file__).resolve().parents[1] / "fixtures/model-configs/muse-glimmer-1.5-30b"
)
F32 = gguf.GGMLQuantizationType.F32
F16 = gguf.GGMLQuantizationType.F16

# The synthetic model. No release has its geometry, its full layers are not
# every fourth, and its window is shorter than the prompt, so nothing the
# reference takes from the header can be a constant in it.
LAYERS, HIDDEN, INTERMEDIATE, VOCABULARY = 5, 24, 40, 37
HEADS, KV_HEADS, HEAD_DIM = 4, 2, 8
SLIDING = (True, False, True, True, False)
WINDOW = 5
# The header's floats as it stores them, in fp32, and the checkpoint's scale
# of q, which the q norm's weights hold. The epsilon is large enough to count
# in every norm that takes it, whatever the norm reads, and the head's
# multiplier takes logits past the cap.
THETA = 60.0
QK_SCALE = 1.75
NORM_EPS = float(np.float32(0.02))
MULTIPLIER = float(np.float32(6.3))
SOFTCAP = 12.0
# The architecture's own epsilon of the two norms that end a sublayer.
POST_NORM_EPS = 1e-8
# Per layer, the scale of its attention's output projection and of its FFN's:
# the small ones put what those two norms read at their epsilon.
OUTPUT_SCALES = ((1e-4, 1.0), (1.0, 1e-4), (1.0, 1.0), (1e-4, 1e-4), (1.0, 1.0))
TOKENS = np.array([3, 17, 0, 36, 5, 5, 22, 9, 30, 1, 14, 28, 7, 7, 19, 2, 33, 11, 5])
# fp32 rounding through the five layers leaves the logits and the residual
# rows within about 1e-6 of the float64 forward, relative to its largest
# value, where a convention gotten wrong (the window a key wider or narrower,
# half-split rotation of the stored rows, the gate's rows moved as q's are,
# another epsilon in either kind of norm, the q scale, the multiplier or the
# cap left out) moves the logits by 0.1 to 1.1 of it: the bound sits between.
TOLERANCE = 1e-5


def header():
    return {
        "general.architecture": "muse-glimmer",
        "muse-glimmer.block_count": LAYERS,
        "muse-glimmer.embedding_length": HIDDEN,
        "muse-glimmer.feed_forward_length": INTERMEDIATE,
        "muse-glimmer.vocab_size": VOCABULARY,
        "muse-glimmer.attention.head_count": HEADS,
        "muse-glimmer.attention.head_count_kv": KV_HEADS,
        "muse-glimmer.attention.key_length": HEAD_DIM,
        "muse-glimmer.attention.value_length": HEAD_DIM,
        "muse-glimmer.attention.layer_norm_rms_epsilon": NORM_EPS,
        "muse-glimmer.attention.sliding_window": WINDOW,
        "muse-glimmer.attention.sliding_window_pattern": list(SLIDING),
        "muse-glimmer.rope.dimension_count": HEAD_DIM,
        "muse-glimmer.rope.freq_base": THETA,
        "muse-glimmer.rope.freq_base_swa": THETA,
        "muse-glimmer.final_logit_softcapping": SOFTCAP,
        "muse-glimmer.logit_scale": MULTIPLIER,
    }


def adjacent_pairs(weight, heads):
    """A q or k projection's rows as the converter stores them: within each
    head, row 2j is the checkpoint's row j and row 2j + 1 its row half + j."""
    dim = weight.shape[0] // heads
    stored = np.empty_like(weight)
    for head in range(heads):
        for j in range(dim // 2):
            stored[head * dim + 2 * j] = weight[head * dim + j]
            stored[head * dim + 2 * j + 1] = weight[head * dim + dim // 2 + j]
    return stored


class SyntheticModel:
    """Random weights as a checkpoint holds them, each [out, in], in float64,
    and the GGUF of them."""

    def __init__(self, seed=5):
        self.rng = np.random.default_rng(seed)
        # Rows from a tenth of a unit row's length to twice it.
        lengths = self.rng.uniform(0.1, 2.0, (VOCABULARY, 1))
        self.embed = self.half(self.normal(VOCABULARY, HIDDEN, scale=1.0) * lengths)
        self.final_norm = self.single(1 + self.normal(HIDDEN, scale=0.1))
        self.lm_head = self.half(self.normal(VOCABULARY, HIDDEN))
        self.layers = [self.layer(*scales) for scales in OUTPUT_SCALES]

    def normal(self, *shape, scale=None):
        scale = 1 / math.sqrt(shape[-1]) if scale is None else scale
        return self.rng.standard_normal(shape) * scale

    @staticmethod
    def half(values):
        """The values an F16 tensor holds of these."""
        return values.astype(np.float16).astype(np.float64)

    @staticmethod
    def single(values):
        """The values an F32 tensor holds of these."""
        return values.astype(np.float32).astype(np.float64)

    def offset_weight(self, center):
        """A norm's weight w whose 1 + w, which the GGUF stores, is near
        center and exact in fp32."""
        return self.single(center + self.normal(HIDDEN, scale=0.1)) - 1

    def layer(self, attention_scale, ffn_scale):
        rows, kv_rows = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
        return {
            "input_norm": self.offset_weight(1.0),
            "q": self.half(self.normal(rows, HIDDEN)),
            "k": self.half(self.normal(kv_rows, HIDDEN)),
            "v": self.half(self.normal(kv_rows, HIDDEN)),
            "gate": self.half(self.normal(rows, HIDDEN)),
            "o": self.single(self.normal(HIDDEN, rows) * attention_scale),
            "post_attention_norm": self.offset_weight(0.6),
            "pre_ffn_norm": self.offset_weight(1.0),
            "ffn_gate": self.half(self.normal(INTERMEDIATE, HIDDEN)),
            "ffn_up": self.half(self.normal(INTERMEDIATE, HIDDEN)),
            "ffn_down": self.single(self.normal(HIDDEN, INTERMEDIATE) * ffn_scale),
            "post_ffn_norm": self.offset_weight(0.6),
        }

    def write(
        self, path: Path, q_norm=QK_SCALE, k_norm=1.0, quantizer=False, scale=()
    ) -> Path:
        """The GGUF the model's converter writes of the checkpoint: a layer's
        norms as 1 + w, the q and k norm weights it synthesizes (the q scale
        and 1), q and k rows in adjacent pairs, each projection [in, out].
        With quantizer, as its quantizer rewrites it: without the rotated
        dimensions' key and every tensor of four dimensions, its trailing
        ones 1. With scale, each output projection's values divided by its
        first value beside a .scale of its values, as an NVFP4 GGUF keeps its
        tensor scales (one value), and an .input_scale."""
        tensors = []

        def add(name, values, kind):
            data = values.astype("<f2" if kind == F16 else "<f4").tobytes()
            dims = list(values.shape[::-1])
            if quantizer:
                dims += [1] * (4 - len(dims))
            tensors.append((name + ".weight", dims, kind, data))

        add("token_embd", self.embed, F16)
        add("output", self.lm_head, F16)
        add("output_norm", self.final_norm, F32)
        for index, w in enumerate(self.layers):
            for name, values, kind in (
                ("attn_norm", 1 + w["input_norm"], F32),
                ("attn_q", adjacent_pairs(w["q"], HEADS), F16),
                ("attn_k", adjacent_pairs(w["k"], KV_HEADS), F16),
                ("attn_v", w["v"], F16),
                ("attn_gate", w["gate"], F16),
                ("attn_q_norm", np.full(HEAD_DIM, q_norm), F32),
                ("attn_k_norm", np.full(HEAD_DIM, k_norm), F32),
                ("attn_output", w["o"] / scale[0] if scale else w["o"], F32),
                ("post_attention_norm", 1 + w["post_attention_norm"], F32),
                ("ffn_norm", 1 + w["pre_ffn_norm"], F32),
                ("ffn_gate", w["ffn_gate"], F16),
                ("ffn_up", w["ffn_up"], F16),
                ("ffn_down", w["ffn_down"], F32),
                ("post_ffw_norm", 1 + w["post_ffn_norm"], F32),
            ):
                add(f"blk.{index}.{name}", values, kind)
            if scale:
                for suffix, values in (("scale", scale), ("input_scale", (3.5,))):
                    data = np.array(values, np.float32).tobytes()
                    name = f"blk.{index}.attn_output.{suffix}"
                    tensors.append((name, [len(values)], F32, data))
        metadata = header()
        if quantizer:
            del metadata[f"{reference.ARCHITECTURE}.rope.dimension_count"]
        return fixture_files.write_gguf(path, metadata, tensors)


def norm64(x, eps):
    return x / math.sqrt(float(np.mean(x * x)) + eps)


def sigmoid64(x):
    return 1 / (1 + np.exp(-x))


def rope64(x, position):
    """The checkpoint's rotation of one head's q or k at a position: the pair
    (i, i + half) turns by position * THETA^(-i / half)."""
    half = len(x) // 2
    turned = np.empty(len(x))
    for i in range(half):
        angle = position * THETA ** (-i / half)
        turned[i] = x[i] * math.cos(angle) - x[i + half] * math.sin(angle)
        turned[i + half] = x[i + half] * math.cos(angle) + x[i] * math.sin(angle)
    return turned


def attention64(w, sliding, normed):
    """A layer's attention output for each of its normed input rows."""
    q, k, v = [], [], []
    for position, row in enumerate(normed):
        heads = np.split(w["q"] @ row, HEADS)
        heads = [norm64(head, NORM_EPS) * QK_SCALE for head in heads]
        kv_heads = [norm64(head, NORM_EPS) for head in np.split(w["k"] @ row, KV_HEADS)]
        if sliding:
            heads = [rope64(head, position) for head in heads]
            kv_heads = [rope64(head, position) for head in kv_heads]
        q.append(heads)
        k.append(kv_heads)
        v.append(np.split(w["v"] @ row, KV_HEADS))
    outputs = []
    for position, row in enumerate(normed):
        # A sliding layer's row attends the WINDOW keys ending at it.
        first = max(0, position - (WINDOW - 1)) if sliding else 0
        context = []
        for head in range(HEADS):
            kv_head = head // (HEADS // KV_HEADS)
            scores = [
                float(q[position][head] @ k[key][kv_head]) / math.sqrt(HEAD_DIM)
                for key in range(first, position + 1)
            ]
            peak = max(scores)
            weights = [math.exp(score - peak) for score in scores]
            total = sum(weights)
            mixed = np.zeros(HEAD_DIM)
            for weight, key in zip(weights, range(first, position + 1)):
                mixed += weight / total * v[key][kv_head]
            context.append(mixed)
        gated = np.concatenate(context) * sigmoid64(w["gate"] @ row)
        outputs.append(w["o"] @ gated)
    return outputs


def forward64(model: SyntheticModel, tokens):
    """The model's logits after each prefix of tokens, [tokens, vocabulary],
    and its residual rows after each layer's attention and after its FFN,
    [layers, 2, tokens, hidden]."""
    x = [norm64(model.embed[token], NORM_EPS) for token in tokens]
    residuals = np.empty((LAYERS, 2, len(tokens), HIDDEN))
    for index, w in enumerate(model.layers):
        normed = [norm64(row, NORM_EPS) * (1 + w["input_norm"]) for row in x]
        attended = attention64(w, SLIDING[index], normed)
        x = [
            row + norm64(out, POST_NORM_EPS) * (1 + w["post_attention_norm"])
            for row, out in zip(x, attended)
        ]
        residuals[index, 0] = x
        for position, row in enumerate(x):
            inner = norm64(row, NORM_EPS) * (1 + w["pre_ffn_norm"])
            gate = w["ffn_gate"] @ inner
            out = w["ffn_down"] @ (gate * sigmoid64(gate) * (w["ffn_up"] @ inner))
            x[position] = row + norm64(out, POST_NORM_EPS) * (1 + w["post_ffn_norm"])
        residuals[index, 1] = x
    logits = []
    for row in x:
        scaled = model.lm_head @ (norm64(row, NORM_EPS) * model.final_norm) * MULTIPLIER
        logits.append(SOFTCAP * np.tanh(scaled / SOFTCAP))
    return np.array(logits), residuals


# The published model's 64 inverse frequencies as its reference
# implementation computes them in fp32, 1 / 500000^(2j / 128) (the power
# correctly rounded, then its reciprocal), worked out with exact arithmetic:
# the bits the engine's own test pins (model_configuration_test.mm).
PUBLISHED_FREQUENCY_BITS = """
    3f800000 3f508ac1 3f29e1c6 3f0a6384 3ee177bc 3eb7ab7d 3e959ee3 3e73c461
    3e4693b0 3e21c3a0 3e03c6a0 3dd6b19c 3daee4ad 3d8e7898 3d681e67 3d3d1684
    3d1a08c8 3cfaf53f 3ccc6f49 3ca68939 3c87a9c3 3c5d06ec 3c340d6d 3c12ac7f
    3beef74f 3bc2aa76 3b9e9402 3b812e35 3b527720 3b2b72dc 3b0baa41 3ae38c10
    3ab95d21 3a970023 3a7603ea 3a486886 3a23418d 3a04fdbf 39d8ac81 39b08199
    398fc8f8 396a426f 393ed4f4 391b7475 38fd45c3 38ce51f5 38a8126b 3888ea0f
    385f10c4 3835b687 381406cb 37f12b80 37c47610 37a00a69 37825f34 37546808
    372d07a7 370cf400 36e5a54d 36bb12c7 369864a7 367848c2 364a41b0 3624c2ff
"""
PUBLISHED_FREQUENCIES = np.array(
    [int(word, 16) for word in PUBLISHED_FREQUENCY_BITS.split()], dtype=np.uint32
).view(np.float32)


class RotaryAnglesTest(unittest.TestCase):
    """The angles are the reference implementation's fp32 ones to the end of
    the published model's window, where their fp32 ulp is 2^-4 rad."""

    def test_the_angles_are_fp32_products_of_the_reference_frequencies(self):
        positions = np.arange(1_048_576 - 4_096, 1_048_576)
        angles = reference.rotary_angles(positions, 128, 500000.0)
        self.assertEqual(angles.dtype, np.float32)
        frequencies = PUBLISHED_FREQUENCIES.astype(np.float64)
        products = positions[:, None].astype(np.float64) * frequencies
        np.testing.assert_array_equal(angles, products.astype(np.float32))
        # A position's angles in float64 are not these: they differ by up to
        # an fp32 ulp of the product.
        exact = positions[:, None] * 500000.0 ** (-np.arange(0, 128, 2) / 128)
        self.assertGreater(np.abs(angles - exact).max(), 2.0**-6)

    def test_the_table_holds_the_cosines_and_sines_of_the_angles(self):
        cos, sin = reference.rotary_table(5, 8, 60.0)
        angles = reference.rotary_angles(np.arange(5), 8, 60.0).astype(np.float64)
        np.testing.assert_array_equal(cos[:, 0], np.cos(angles).astype(np.float32))
        np.testing.assert_array_equal(sin[:, 0], np.sin(angles).astype(np.float32))


class LayoutTest(unittest.TestCase):
    """The published GGUF's header: its scalars, and its tensors' names over
    one value each."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model.gguf"
        self.values = json.loads((FIXTURES / "gguf-metadata.json").read_text())
        table = json.loads((FIXTURES / "gguf-tensors.json").read_text())
        self.tensors = [
            (name, [1] * len(shape), F32, bytes(4))
            for name, (_, shape) in table.items()
        ]

    def model(self, values=None, tensors=None):
        fixture_files.write_gguf(
            self.path,
            self.values if values is None else values,
            self.tensors if tensors is None else tensors,
        )
        return reference.MuseGlimmerModel(self.path)

    def test_the_published_header_gives_the_layout(self):
        layout = self.model().layout
        self.assertEqual(
            (layout.layers, layout.hidden, layout.intermediate), (52, 6656, 19968)
        )
        self.assertEqual((layout.heads, layout.kv_heads, layout.head_dim), (32, 2, 128))
        self.assertEqual((layout.window, layout.rope_theta), (2048, 500000.0))
        full = [layer for layer in range(52) if not layout.sliding[layer]]
        self.assertEqual(full, list(range(3, 52, 4)))
        self.assertEqual(layout.norm_eps, float(np.float32(1e-5)))
        self.assertEqual(layout.logit_scale, float(np.float32(0.19611613513818404)))
        self.assertEqual(layout.logit_softcap, 20.0)

    def test_a_header_the_forward_pass_does_not_implement_is_refused_by_name(self):
        key = "muse-glimmer."
        pattern = self.values[key + "attention.sliding_window_pattern"]
        for change, message in (
            ({"general.architecture": "flint"}, "is a flint GGUF, not muse-glimmer"),
            ({key + "attention.value_length": 64}, "one head dimension"),
            ({key + "rope.dimension_count": 64}, "rotates the whole head"),
            ({key + "rope.freq_base_swa": 10000.0}, "rotate by rope.freq_base"),
            ({key + "rope.scaling.type": "yarn"}, "no yarn rope.scaling"),
            (
                {key + "attention.sliding_window_pattern": pattern[:-1]},
                "names every layer",
            ),
            # A key left out.
            ({key + "logit_scale": None}, "lacks muse-glimmer.logit_scale"),
            (
                {key + "final_logit_softcapping": None},
                "lacks muse-glimmer.final_logit_softcapping",
            ),
        ):
            values = {
                name: value
                for name, value in (self.values | change).items()
                if value is not None
            }
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.model(values)

    def test_a_missing_gate_and_a_tensor_it_does_not_read_are_refused_by_name(self):
        gate = "blk.7.attn_gate.weight"
        without = [tensor for tensor in self.tensors if tensor[0] != gate]
        self.assertEqual(len(without), len(self.tensors) - 1)
        with self.assertRaisesRegex(ValueError, r"lacks blk\.7\.attn_gate\.weight"):
            self.model(tensors=without)
        # The model has no biases: a GGUF with one holds another model.
        bias = ("blk.7.attn_q.bias", [1], F32, bytes(4))
        with self.assertRaisesRegex(ValueError, r"holds blk\.7\.attn_q\.bias, which"):
            self.model(tensors=[*self.tensors, bias])


class ForwardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.synthetic = SyntheticModel()
        cls.path = cls.synthetic.write(Path(cls.directory.name) / "model.gguf")
        cls.model = reference.MuseGlimmerModel(cls.path)
        cls.logits, cls.residuals = forward64(cls.synthetic, TOKENS)

    def forward(self, model=None, **options):
        with contextlib.redirect_stderr(io.StringIO()):
            return reference.forward(model or self.model, TOKENS, **options)

    def assert_close(self, got, expected):
        np.testing.assert_allclose(
            got, expected, rtol=0, atol=TOLERANCE * np.abs(expected).max()
        )

    def test_the_header_gives_the_layout(self):
        layout = self.model.layout
        self.assertEqual(
            (layout.layers, layout.hidden, layout.intermediate, layout.vocabulary),
            (LAYERS, HIDDEN, INTERMEDIATE, VOCABULARY),
        )
        self.assertEqual(
            (layout.heads, layout.kv_heads, layout.head_dim, layout.window),
            (HEADS, KV_HEADS, HEAD_DIM, WINDOW),
        )
        self.assertEqual(layout.sliding, SLIDING)
        self.assertEqual(
            (layout.rope_theta, layout.norm_eps, layout.logit_scale),
            (THETA, NORM_EPS, MULTIPLIER),
        )
        self.assertEqual(layout.logit_softcap, SOFTCAP)

    def test_logits_and_residual_rows_match_the_definition_in_float64(self):
        # The cap counts: some logits exceed it before it bends them.
        self.assertGreater(np.abs(self.logits).max(), SOFTCAP * math.tanh(1))
        # At once, and in attention blocks and head slices shorter than the
        # window, the prompt and the vocabulary.
        for attention_rows, head_rows in ((256, 16384), (3, 16)):
            with (
                self.subTest(attention_rows=attention_rows),
                mock.patch.object(reference, "ATTENTION_ROWS", attention_rows),
                mock.patch.object(reference, "HEAD_ROWS", head_rows),
            ):
                result = self.forward(residual_layers=[3, 1])
                self.assertEqual(result.logits.dtype, np.float32)
                self.assertEqual(result.logits.shape, (len(TOKENS), VOCABULARY))
                self.assert_close(result.logits, self.logits)
                # A sliding layer's rows and a full layer's, in the order asked.
                self.assert_close(result.residuals, self.residuals[[3, 1]])
                self.assert_close(
                    result.residual_norms, np.linalg.norm(self.residuals, axis=-1)
                )

    def test_a_quantizer_s_gguf_runs_as_its_converter_s(self):
        # Its header without the rotated dimensions (the whole head) and its
        # tensors of four dimensions.
        path = self.synthetic.write(
            Path(self.directory.name) / "quantizer.gguf", quantizer=True
        )
        self.assert_close(
            self.forward(reference.MuseGlimmerModel(path)).logits, self.logits
        )

    def test_a_projection_takes_its_tensor_scale_and_not_its_input_scale(self):
        # Halved output projections beside a .scale of 2: the same model.
        directory = Path(self.directory.name)
        path = self.synthetic.write(directory / "scaled.gguf", scale=(2.0,))
        self.assert_close(
            self.forward(reference.MuseGlimmerModel(path)).logits, self.logits
        )
        # A .scale of more than one value (one a channel) is refused by name.
        path = self.synthetic.write(directory / "channels.gguf", scale=(2.0, 2.0))
        with self.assertRaisesRegex(
            ValueError, r"blk\.\d+\.attn_output\.scale of shape \[2\]"
        ):
            self.forward(reference.MuseGlimmerModel(path))

    def test_the_stored_q_and_k_norm_weights_are_both_applied(self):
        # Scores are q.k: twice the q weights over half the k weights is the
        # same model.
        path = self.synthetic.write(
            Path(self.directory.name) / "split.gguf", q_norm=2 * QK_SCALE, k_norm=0.5
        )
        split = self.forward(reference.MuseGlimmerModel(path)).logits
        self.assert_close(split, self.logits)

    def test_the_dump_is_a_logits_dump_with_the_named_layers_rows(self):
        out = Path(self.directory.name) / "reference"
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            reference.write_reference(
                self.path, TOKENS, out, residual_layers=[3, 1], records=4
            )
        summary = logit_compare.compare(out, out)
        self.assertEqual((summary["records"], summary["top1_agreement"]), (4, 1.0))
        np.testing.assert_array_equal(np.load(out / "tokens.npy"), TOKENS)
        logits = np.load(out / "logits.npy")
        self.assert_close(logits, self.logits)
        prefixes = [
            int(line.split()[1])
            for line in (out / "records.txt").read_text().splitlines()
        ]
        self.assertEqual(prefixes[-1], len(TOKENS) - 1)
        dumped = np.fromfile(out / "logits.f32", dtype="<f4").reshape(len(prefixes), -1)
        np.testing.assert_array_equal(dumped, logits[[n - 1 for n in prefixes]])
        norms = np.load(out / "residual_norms.npy")
        residuals = np.load(out / "residuals.npy")
        self.assertEqual(norms.shape, (LAYERS, 2, len(TOKENS)))
        self.assert_close(residuals, self.residuals[[3, 1]])
        np.testing.assert_allclose(
            np.linalg.norm(residuals, axis=-1), norms[[3, 1]], rtol=1e-6
        )
        description = json.loads((out / "reference.json").read_text())
        self.assertEqual(description["gguf_bytes"], self.path.stat().st_size)
        self.assertEqual(description["layout"]["window"], WINDOW)
        self.assertEqual(
            (
                description["tokens"],
                description["residual_layers"],
                description["records"],
            ),
            (len(TOKENS), [3, 1], prefixes),
        )


# A checkpoint of the model, the release's BF16 or its Model Optimizer NVFP4,
# of a geometry whose rows are whole NVFP4 groups of 16, beside a GGUF of the
# same values in its converter's layout.
CHECKPOINT_LAYERS, CHECKPOINT_HIDDEN, CHECKPOINT_INTERMEDIATE = 3, 32, 48
CHECKPOINT_VOCABULARY = 40
CHECKPOINT_SLIDING = (True, False, True)
# E2M1's magnitudes by code, its sign bit 3, written out here.
E2M1_VALUES = (0, 0.5, 1, 1.5, 2, 3, 4, 6)


def e4m3(byte):
    """An E4M3 byte's value: bias 7, subnormal below exponent 1."""
    exponent, mantissa = (byte >> 3) & 15, byte & 7
    if exponent:
        magnitude = (1 + mantissa / 8) * 2.0 ** (exponent - 7)
    else:
        magnitude = mantissa / 8 * 2.0**-6
    return -magnitude if byte & 0x80 else magnitude


def bfloat16(values):
    """The BF16 bits of values, rounded to nearest, and their fp32 values."""
    bits = ((values.astype(np.float32).view(np.uint32) + 0x8000) >> 16).astype("<u2")
    return bits, (bits.astype(np.uint32) << 16).view(np.float32)


# The forms a checkpoint stores its projections, head and token table in:
# its release's BF16, its Model Optimizer one's NVFP4, its packed INT4 one's
# fractional_q4, and an MLX conversion's 4-bit affine (by mlx-vlm's names),
# here in groups of 16, which the small widths divide.
FORMS = ("bf16", "nvfp4", "int4", "mlx")
GROUP = 16


class SyntheticCheckpoint:
    """Seeded tensors of a checkpoint, name: (shape, dtype, bytes), each
    module's and norm's fp32 values by transformers' names, and its
    config.json."""

    def __init__(self, form, seed=11):
        self.rng = np.random.default_rng(seed)
        self.form, self.tensors, self.values = form, {}, {}
        hidden, rows, kv_rows = CHECKPOINT_HIDDEN, HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
        prefix = "model.language_model."
        self.module(prefix + "embed_tokens", CHECKPOINT_VOCABULARY, hidden)
        self.module("lm_head", CHECKPOINT_VOCABULARY, hidden)
        self.norm(prefix + "norm", 1.0)
        for layer in range(CHECKPOINT_LAYERS):
            p = f"{prefix}layers.{layer}."
            self.norm(p + "input_layernorm", 0.0)
            for name, shape in (
                ("self_attn.q_proj", (rows, hidden)),
                ("self_attn.k_proj", (kv_rows, hidden)),
                ("self_attn.v_proj", (kv_rows, hidden)),
                ("self_attn.gate_proj", (rows, hidden)),
                ("self_attn.o_proj", (hidden, rows)),
                ("mlp.gate_proj", (CHECKPOINT_INTERMEDIATE, hidden)),
                ("mlp.up_proj", (CHECKPOINT_INTERMEDIATE, hidden)),
                ("mlp.down_proj", (hidden, CHECKPOINT_INTERMEDIATE)),
            ):
                self.module(p + name, *shape, activations=name.startswith("mlp."))
            self.norm(p + "post_attention_layernorm", -0.4)
            self.norm(p + "pre_feedforward_layernorm", 0.0)
            self.norm(p + "post_feedforward_layernorm", -0.4)
        if self.form == "int4":
            self.tensors["model.vision_tower.layers.0.attn.v_proj.weight"] = (
                [1, 32],
                "I8",
                bytes(32),
            )
        # A tower's tensor, which the forward pass of text does not read.
        self.tensors[self.stored_name("model.vision_projection.weight")] = (
            [hidden, 8],
            "BF16",
            bytes(2 * hidden * 8),
        )

    def stored_name(self, name):
        """A transformers name as the checkpoint names it: mlx-vlm's for an
        MLX conversion."""
        if self.form != "mlx":
            return name
        if name.startswith("model.language_model."):
            return "language_model.model." + name.removeprefix("model.language_model.")
        return (
            name.replace("model.", "", 1)
            if name.startswith("model.")
            else "language_model." + name
        )

    def norm(self, name, center):
        noise = self.rng.standard_normal(CHECKPOINT_HIDDEN) * 0.25
        bits, values = bfloat16(center + noise)
        self.tensors[self.stored_name(name) + ".weight"] = (
            [CHECKPOINT_HIDDEN],
            "BF16",
            bits.tobytes(),
        )
        self.values[name] = values

    def module(self, name, rows, columns, activations=False):
        if self.form == "bf16":
            noise = self.rng.standard_normal((rows, columns)) / math.sqrt(columns)
            bits, values = bfloat16(noise)
            self.tensors[name + ".weight"] = ([rows, columns], "BF16", bits.tobytes())
            self.values[name] = values
            return
        if self.form == "int4":
            # Codes, F16 scales and fractional zero points of each group, each
            # value (code + o) * s rounded once to fp32 and then to bf16.
            groups = columns // GROUP
            codes = self.rng.integers(0, 16, (rows, columns), dtype=np.uint8)
            scales = (
                self.rng.uniform(0.5, 1.5, (rows, groups)) / (6 * math.sqrt(columns))
            ).astype("<f2")
            offsets = self.rng.uniform(-12, -3, (rows, groups)).astype("<f2")
            self.tensors[name + ".weight_packed"] = (
                [rows, columns // 2],
                "U8",
                (codes[:, 0::2] | codes[:, 1::2] << 4).tobytes(),
            )
            self.tensors[name + ".weight_scale"] = (
                [rows, groups],
                "F16",
                scales.tobytes(),
            )
            self.tensors[name + ".weight_offset"] = (
                [rows, groups],
                "F16",
                offsets.tobytes(),
            )
            values = np.empty((rows, columns), np.float32)
            for row in range(rows):
                for column in range(columns):
                    group = column // GROUP
                    exact = np.float32(
                        (float(codes[row, column]) + float(offsets[row, group]))
                        * float(scales[row, group])
                    ).view(np.uint32)
                    # To the nearest bf16, ties to even.
                    even = (exact + 0x7FFF + ((exact >> 16) & 1)) & 0xFFFF0000
                    values[row, column] = np.uint32(even).view(np.float32)
            self.values[name] = values
            return
        if self.form == "mlx":
            # 4-bit codes, a little-endian bit string of U32 words, and BF16
            # scales and biases of each group, each value scale * code + bias.
            groups, stored = columns // GROUP, self.stored_name(name)
            codes = self.rng.integers(0, 16, (rows, columns), dtype=np.uint8)
            scale_bits, scales = bfloat16(
                self.rng.uniform(0.5, 1.5, (rows, groups)) / (8 * math.sqrt(columns))
            )
            bias_bits, biases = bfloat16(
                -7.5 * scales * self.rng.uniform(0.8, 1.2, (rows, groups))
            )
            packed = (codes[:, 0::2] | codes[:, 1::2] << 4).view("<u4")
            self.tensors[stored + ".weight"] = (
                [rows, columns // 8],
                "U32",
                packed.tobytes(),
            )
            self.tensors[stored + ".scales"] = (
                [rows, groups],
                "BF16",
                scale_bits.tobytes(),
            )
            self.tensors[stored + ".biases"] = (
                [rows, groups],
                "BF16",
                bias_bits.tobytes(),
            )
            self.values[name] = (
                codes.astype(np.float32) * np.repeat(scales, GROUP, axis=1)
                + np.repeat(biases, GROUP, axis=1)
            ).astype(np.float32)
            return
        codes = self.rng.integers(0, 256, (rows, columns // 2), dtype=np.uint8)
        scales = self.rng.integers(0x20, 0x48, (rows, columns // 16), dtype=np.uint8)
        # A tensor scale that gives its values the BF16 model's magnitudes,
        # which the q and k norms' epsilon leaves their own.
        g = np.float32(self.rng.uniform(0.5, 1.5) / (4 * math.sqrt(columns)))
        self.tensors[name + ".weight"] = ([rows, columns // 2], "U8", codes.tobytes())
        self.tensors[name + ".weight_scale"] = (
            [rows, columns // 16],
            "F8_E4M3",
            scales.tobytes(),
        )
        self.tensors[name + ".weight_scale_2"] = ([], "F32", g.tobytes())
        if activations:
            self.tensors[name + ".input_scale"] = ([], "F32", np.float32(3.5).tobytes())
        # Each value code * scale * g, the low nibble the first of a byte's
        # two, rounded once to fp32.
        values = np.empty((rows, columns))
        for row in range(rows):
            for column in range(columns):
                code = codes[row, column // 2] >> (4 * (column % 2)) & 15
                e2m1 = E2M1_VALUES[code & 7] * (-1 if code & 8 else 1)
                scale = e4m3(int(scales[row, column // 16]))
                values[row, column] = e2m1 * scale * float(g)
        self.values[name] = values.astype(np.float32)

    def config(self):
        text = {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": CHECKPOINT_LAYERS,
            "hidden_size": CHECKPOINT_HIDDEN,
            "intermediate_size": CHECKPOINT_INTERMEDIATE,
            "vocab_size": CHECKPOINT_VOCABULARY,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "sliding_window": WINDOW,
            "layer_types": [
                "sliding_attention" if sliding else "full_attention"
                for sliding in CHECKPOINT_SLIDING
            ],
            "layer_rope_theta": [
                THETA if sliding else 0 for sliding in CHECKPOINT_SLIDING
            ],
            "rope_parameters": {"rope_theta": THETA, "rope_type": "default"},
            "rms_norm_eps": NORM_EPS,
            "post_norm_eps": POST_NORM_EPS,
            "qk_scale_factor": QK_SCALE,
            "output_multiplier": MULTIPLIER,
            "final_logit_softcapping": SOFTCAP,
        }
        config = {"model_type": "muse_glimmer", "text_config": text}
        if self.form == "nvfp4":
            config["quantization_config"] = {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
            }
        if self.form == "int4":
            config["quantization_config"] = {
                "quant_method": "fractional_q4",
                "format": "packed",
                "bits": 4,
                "group_size": GROUP,
            }
        if self.form == "mlx":
            quantization = {"group_size": GROUP, "bits": 4, "mode": "affine"}
            config |= {
                "quantization": quantization,
                "quantization_config": quantization,
            }
        return config

    def write(self, directory: Path, tensors=None) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(self.config()))
        fixture_files.write_safetensors(
            directory / "model.safetensors",
            self.tensors if tensors is None else tensors,
        )
        return directory

    def write_gguf(self, path: Path) -> Path:
        """A GGUF of these values in its converter's layout, every tensor F32:
        a layer's norms the fp32 1 + w (Meta's GGUF rounds it to bf16), q and
        k rows in adjacent pairs, the q and k norms' weights it synthesizes."""
        values, prefix, tensors, one = (
            self.values,
            "model.language_model.",
            [],
            np.float32(1),
        )

        def add(name, array):
            data = np.asarray(array, np.float32).astype("<f4")
            tensors.append(
                (name + ".weight", list(data.shape[::-1]), F32, data.tobytes())
            )

        add("token_embd", values[prefix + "embed_tokens"])
        add("output", values["lm_head"])
        add("output_norm", values[prefix + "norm"])
        for layer in range(CHECKPOINT_LAYERS):
            p, b = f"{prefix}layers.{layer}.", f"blk.{layer}."
            for name, array in (
                ("attn_norm", one + values[p + "input_layernorm"]),
                ("attn_q", adjacent_pairs(values[p + "self_attn.q_proj"], HEADS)),
                ("attn_k", adjacent_pairs(values[p + "self_attn.k_proj"], KV_HEADS)),
                ("attn_v", values[p + "self_attn.v_proj"]),
                ("attn_gate", values[p + "self_attn.gate_proj"]),
                ("attn_q_norm", np.full(HEAD_DIM, QK_SCALE)),
                ("attn_k_norm", np.full(HEAD_DIM, 1.0)),
                ("attn_output", values[p + "self_attn.o_proj"]),
                ("post_attention_norm", one + values[p + "post_attention_layernorm"]),
                ("ffn_norm", one + values[p + "pre_feedforward_layernorm"]),
                ("ffn_gate", values[p + "mlp.gate_proj"]),
                ("ffn_up", values[p + "mlp.up_proj"]),
                ("ffn_down", values[p + "mlp.down_proj"]),
                ("post_ffw_norm", one + values[p + "post_feedforward_layernorm"]),
            ):
                add(b + name, array)
        metadata = header() | {
            "muse-glimmer.block_count": CHECKPOINT_LAYERS,
            "muse-glimmer.embedding_length": CHECKPOINT_HIDDEN,
            "muse-glimmer.feed_forward_length": CHECKPOINT_INTERMEDIATE,
            "muse-glimmer.vocab_size": CHECKPOINT_VOCABULARY,
            "muse-glimmer.attention.sliding_window_pattern": list(CHECKPOINT_SLIDING),
        }
        return fixture_files.write_gguf(path, metadata, tensors)


class CheckpointTest(unittest.TestCase):
    """The reference reading a checkpoint, its release's or its Model
    Optimizer one's, against a GGUF of the same values in its converter's
    layout."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.tokens = np.array([3, 17, 0, 36, 5, 5, 22, 9, 30, 1, 14, 28, 7, 39])

    def forward(self, model):
        with contextlib.redirect_stderr(io.StringIO()):
            return reference.forward(model, self.tokens, residual_layers=[0, 1, 2])

    def test_nvfp4_is_dequantized_exactly_its_activation_scales_unread(self):
        synthetic = SyntheticCheckpoint("nvfp4")
        model = reference.MuseGlimmerCheckpoint(
            synthetic.write(self.directory / "nvfp4")
        )
        values, p = synthetic.values, "model.language_model."
        for got, expected in (
            (model.weight(1, "attn_q"), values[p + "layers.1.self_attn.q_proj"]),
            (model.weight(2, "ffn_down"), values[p + "layers.2.mlp.down_proj"]),
            (
                model.tensor("token_embd.weight", self.tokens),
                values[p + "embed_tokens"][self.tokens],
            ),
            (model.tensor("output.weight", slice(5, 20)), values["lm_head"][5:20]),
            # A layer's norms 1 + w, the final norm w, the q and k norms the
            # config's scale and 1.
            (
                model.weight(0, "ffn_norm"),
                np.float32(1) + values[p + "layers.0.pre_feedforward_layernorm"],
            ),
            (model.tensor("output_norm.weight"), values[p + "norm"]),
            (model.weight(0, "attn_q_norm"), np.full(HEAD_DIM, QK_SCALE, np.float32)),
            (model.weight(0, "attn_k_norm"), np.ones(HEAD_DIM, np.float32)),
        ):
            np.testing.assert_array_equal(got, expected)
        self.assertEqual(
            model.describe()["weights"], "NVFP4, served W4A16 (input_scale not read)"
        )

    def test_int4_and_mlx_are_dequantized_as_their_formats_state(self):
        # fractional_q4: (code + o) * s rounded to bf16, its trained values;
        # MLX affine, by mlx-vlm's names: scale * code + bias in fp32.
        for form, weights in (
            ("int4", "fractional_q4, its trained bf16 values"),
            ("mlx", "MLX affine"),
        ):
            with self.subTest(form=form):
                synthetic = SyntheticCheckpoint(form)
                model = reference.MuseGlimmerCheckpoint(
                    synthetic.write(self.directory / form)
                )
                values, p = synthetic.values, "model.language_model."
                for got, expected in (
                    (
                        model.weight(1, "attn_q"),
                        values[p + "layers.1.self_attn.q_proj"],
                    ),
                    (model.weight(2, "ffn_down"), values[p + "layers.2.mlp.down_proj"]),
                    (
                        model.tensor("token_embd.weight", self.tokens),
                        values[p + "embed_tokens"][self.tokens],
                    ),
                    (
                        model.tensor("output.weight", slice(5, 20)),
                        values["lm_head"][5:20],
                    ),
                    (
                        model.weight(0, "ffn_norm"),
                        np.float32(1)
                        + values[p + "layers.0.pre_feedforward_layernorm"],
                    ),
                    (model.tensor("output_norm.weight"), values[p + "norm"]),
                ):
                    np.testing.assert_array_equal(got, expected)
                self.assertEqual(model.describe()["weights"], weights)

    def test_mlx_root_head_and_half_norms(self):
        synthetic = SyntheticCheckpoint("mlx")
        tensors = synthetic.tensors.copy()
        for part in ("weight", "scales", "biases"):
            tensors[f"lm_head.{part}"] = tensors.pop(f"language_model.lm_head.{part}")
        for name, (shape, dtype, raw) in tensors.items():
            if name.endswith("norm.weight"):
                values = reference.widen_bfloat16(np.frombuffer(raw, dtype="<u2"))
                tensors[name] = shape, "F16", values.astype("<f2").tobytes()
        model = reference.MuseGlimmerCheckpoint(
            synthetic.write(self.directory / "root-head", tensors)
        )
        original = reference.MuseGlimmerCheckpoint(
            synthetic.write(self.directory / "nested-head")
        )
        np.testing.assert_array_equal(
            self.forward(model).logits, self.forward(original).logits
        )

    def test_a_checkpoint_runs_as_its_converted_gguf(self):
        for form in FORMS:
            with self.subTest(form=form):
                synthetic = SyntheticCheckpoint(form)
                checkpoint = reference.MuseGlimmerCheckpoint(
                    synthetic.write(self.directory / f"checkpoint-{form}")
                )
                converted = reference.MuseGlimmerModel(
                    synthetic.write_gguf(self.directory / f"converted-{form}.gguf")
                )
                ran, expected = self.forward(checkpoint), self.forward(converted)
                scale = np.abs(expected.logits).max()
                np.testing.assert_allclose(
                    ran.logits, expected.logits, rtol=0, atol=TOLERANCE * scale
                )
                np.testing.assert_allclose(
                    ran.residuals,
                    expected.residuals,
                    rtol=0,
                    atol=TOLERANCE * np.abs(expected.residuals).max(),
                )
                # Its q and k rows read as a GGUF's adjacent pairs would be
                # another model.
                with mock.patch.object(
                    reference.MuseGlimmerCheckpoint, "half_split", False
                ):
                    adjacent = self.forward(checkpoint).logits
                self.assertGreater(
                    np.abs(adjacent - expected.logits).max(), 100 * TOLERANCE * scale
                )

    def test_what_a_checkpoint_lacks_or_does_not_read_is_refused_by_name(self):
        synthetic = SyntheticCheckpoint("nvfp4")
        p = "model.language_model.layers.1."
        ungated = {
            name: tensor
            for name, tensor in synthetic.tensors.items()
            if not name.startswith(p + "self_attn.gate_proj.")
        }
        with self.assertRaisesRegex(
            ValueError, r"lacks model\.language_model\.layers\.1\.self_attn\.gate_proj"
        ):
            reference.MuseGlimmerCheckpoint(
                synthetic.write(self.directory / "ungated", ungated)
            )
        normed = synthetic.tensors | {
            p + "self_attn.q_norm.weight": ([HEAD_DIM], "BF16", bytes(2 * HEAD_DIM))
        }
        with self.assertRaisesRegex(
            ValueError, r"holds model\.language_model\.layers\.1\.self_attn\.q_norm"
        ):
            reference.MuseGlimmerCheckpoint(
                synthetic.write(self.directory / "normed", normed)
            )
        directory = synthetic.write(self.directory / "gptq")
        config = synthetic.config() | {"quantization_config": {"quant_method": "gptq"}}
        (directory / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(
            ValueError, "quantized by gptq, not modelopt, fractional_q4 or MLX"
        ):
            reference.MuseGlimmerCheckpoint(directory)
        # An INT4 module without its zero points.
        int4 = SyntheticCheckpoint("int4")
        unzeroed = {
            name: tensor
            for name, tensor in int4.tensors.items()
            if name != p + "mlp.up_proj.weight_offset"
        }
        with self.assertRaisesRegex(
            ValueError,
            r"lacks model\.language_model\.layers\.1\.mlp\.up_proj\.weight_offset",
        ):
            reference.MuseGlimmerCheckpoint(
                int4.write(self.directory / "unzeroed", unzeroed)
            )


# The synthetic DFlash2 draft of that model. No release has its geometry
# either: three taps, target layers that are not evenly spread (a sliding
# layer, a full one and the last), a mask token that is not the vocabulary's
# last, and a rotation base and an epsilon of its own, so that it takes none
# of them from the target.
DRAFT_LAYERS, DRAFT_HEADS, DRAFT_KV_HEADS, DRAFT_HEAD_DIM = 2, 4, 2, 6
DRAFT_INTERMEDIATE, DRAFT_GROUP, DRAFT_TAPS, DRAFT_RANK, DRAFT_TOP = 32, 4, 3, 5, 16
DRAFT_TARGET_LAYERS = (0, 3, 4)
DRAFT_MASK = 31
DRAFT_THETA = 40.0
DRAFT_EPS = 0.03
DRAFT_WINDOW = 32
# Blocks after a short context and after a longer one, of the rows a Splash
# cycle drafts.
DRAFT_ANCHORS = (2, 7, 11)
DRAFT_ROWS = 8
# fp32 rounding through the target's five layers and the draft's two leaves
# the lattice's scores within about 2e-6 of the float64 forward, relative to
# their largest value, where a convention gotten wrong moves the logits by 0.3
# to 5 of it (DraftTest): the bound sits between.
DRAFT_TOLERANCE = 1e-5


def bfloat(values):
    """The values a BF16 tensor holds of these, in float64."""
    return bfloat16(np.asarray(values))[1].astype(np.float64)


class SyntheticDraft:
    """Random weights as a draft's release holds them, in float64, and its
    directory: config.json and BF16 model.safetensors."""

    def __init__(self, seed=11):
        rng = np.random.default_rng(seed)

        def normal(*shape, scale=None):
            scale = 1 / math.sqrt(shape[-1]) if scale is None else scale
            return bfloat(rng.standard_normal(shape) * scale)

        def weight(*shape):
            return bfloat(1 + rng.standard_normal(shape) * 0.1)

        q, kv = DRAFT_HEADS * DRAFT_HEAD_DIM, DRAFT_KV_HEADS * DRAFT_HEAD_DIM
        self.tensors = {
            "fc.weight": normal(HIDDEN, HIDDEN * len(DRAFT_TARGET_LAYERS)),
            "hidden_norm.weight": weight(HIDDEN),
            "norm.weight": weight(HIDDEN),
            "candidate_selector.hidden_projection.weight": normal(DRAFT_RANK, HIDDEN),
            "candidate_selector.predecessor_codebook": normal(
                VOCABULARY, DRAFT_RANK, scale=1.0
            ),
            "candidate_selector.successor_codebook": normal(
                VOCABULARY, DRAFT_RANK, scale=1.0
            ),
        }
        for layer in range(DRAFT_LAYERS):
            prefix = f"layers.{layer}."
            self.tensors |= {
                prefix + "input_layernorm.weight": weight(HIDDEN),
                prefix + "post_attention_layernorm.weight": weight(HIDDEN),
                prefix + "self_attn.q_proj.weight": normal(q, HIDDEN),
                prefix + "self_attn.k_proj.weight": normal(kv, HIDDEN),
                prefix + "self_attn.v_proj.weight": normal(kv, HIDDEN),
                prefix + "self_attn.o_proj.weight": normal(HIDDEN, q),
                prefix + "self_attn.q_norm.weight": weight(DRAFT_HEAD_DIM),
                prefix + "self_attn.k_norm.weight": weight(DRAFT_HEAD_DIM),
                prefix + "mlp.gate_proj.weight": normal(DRAFT_INTERMEDIATE, HIDDEN),
                prefix + "mlp.up_proj.weight": normal(DRAFT_INTERMEDIATE, HIDDEN),
                prefix + "mlp.down_proj.weight": normal(HIDDEN, DRAFT_INTERMEDIATE),
            }
            for convolution in ("attention_conv", "mlp_conv"):
                # A base kernel near the identity, as a release's is, with
                # weight on the rows before.
                base = rng.standard_normal((2, DRAFT_TAPS, HIDDEN)) * 0.2
                base[:, 0] += 1
                self.tensors |= {
                    f"{prefix}{convolution}.base_kernel": bfloat(base),
                    f"{prefix}{convolution}.kernel_projection.weight": normal(
                        2 * DRAFT_TAPS * (HIDDEN // DRAFT_GROUP), HIDDEN, scale=0.1
                    ),
                }

    def config(self):
        return {
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": HIDDEN,
            "intermediate_size": DRAFT_INTERMEDIATE,
            "num_hidden_layers": DRAFT_LAYERS,
            "num_attention_heads": DRAFT_HEADS,
            "num_key_value_heads": DRAFT_KV_HEADS,
            "head_dim": DRAFT_HEAD_DIM,
            "rms_norm_eps": DRAFT_EPS,
            "rope_parameters": {"rope_theta": DRAFT_THETA, "rope_type": "default"},
            "vocab_size": VOCABULARY,
            "is_causal": False,
            "sliding_window": DRAFT_WINDOW,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": DRAFT_MASK,
                "target_layer_ids": list(DRAFT_TARGET_LAYERS),
                "conv_kernel_size": DRAFT_TAPS,
                "conv_group_size": DRAFT_GROUP,
                "selector_rank": DRAFT_RANK,
                "selector_top_k": DRAFT_TOP,
            },
        }

    def write(self, directory: Path, config=None, dtypes=None) -> Path:
        """The draft's directory; dtypes names tensors written as another
        type than BF16."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(config or self.config()))
        tensors = {}
        for name, values in self.tensors.items():
            dtype = (dtypes or {}).get(name, "BF16")
            data = (
                bfloat16(values)[0].tobytes()
                if dtype == "BF16"
                else values.astype("<f4").tobytes()
            )
            tensors[name] = (list(values.shape), dtype, data)
        fixture_files.write_safetensors(directory / "model.safetensors", tensors)
        return directory


def draft_rope64(x, position):
    """The draft's rotation of one head's q or k at a position: the pair (i,
    i + half) turns by position * DRAFT_THETA^(-i / half)."""
    half = len(x) // 2
    turned = np.empty(len(x))
    for i in range(half):
        angle = position * DRAFT_THETA ** (-i / half)
        turned[i] = x[i] * math.cos(angle) - x[i + half] * math.sin(angle)
        turned[i + half] = x[i + half] * math.cos(angle) + x[i] * math.sin(angle)
    return turned


def draft64(
    model: SyntheticModel, draft: SyntheticDraft, tokens, target_rows, anchor, rows
):
    """The draft's lattice after the tokens before tokens[anchor], straight
    from its definition, one row, one head, one key and one channel at a time:
    each proposal position's logits over the vocabulary and its row through
    the selector's projection."""
    w = draft.tensors

    def norm(x, name):
        return norm64(x, DRAFT_EPS) * w[name]

    context = [
        norm(w["fc.weight"] @ row, "hidden_norm.weight") for row in target_rows[:anchor]
    ]
    block = [
        model.embed[token] for token in [tokens[anchor]] + [DRAFT_MASK] * (rows - 1)
    ]
    for layer in range(DRAFT_LAYERS):
        prefix = f"layers.{layer}."
        attn = prefix + "self_attn."

        def convolution(xs, coefficients, base):
            out = []
            for row in range(rows):
                values = np.zeros(HIDDEN)
                for channel in range(HIDDEN):
                    for tap in range(DRAFT_TAPS):
                        if row >= tap:
                            kernel = (
                                base[tap, channel]
                                + coefficients[row][tap, channel // DRAFT_GROUP]
                            )
                            values[channel] += kernel * xs[row - tap][channel]
                out.append(values)
            return out

        def attention(xs):
            keys, values = [], []
            for position, row in list(enumerate(context)) + [
                (anchor + i, x) for i, x in enumerate(xs)
            ]:
                heads = np.split(w[attn + "k_proj.weight"] @ row, DRAFT_KV_HEADS)
                keys.append(
                    [
                        draft_rope64(norm(head, attn + "k_norm.weight"), position)
                        for head in heads
                    ]
                )
                values.append(np.split(w[attn + "v_proj.weight"] @ row, DRAFT_KV_HEADS))
            outputs = []
            for i, row in enumerate(xs):
                mixed = []
                for head, q in enumerate(
                    np.split(w[attn + "q_proj.weight"] @ row, DRAFT_HEADS)
                ):
                    q = draft_rope64(norm(q, attn + "q_norm.weight"), anchor + i)
                    kv_head = head // (DRAFT_HEADS // DRAFT_KV_HEADS)
                    # Every token before the anchor and every row of the block.
                    scores = [
                        float(q @ key[kv_head]) / math.sqrt(DRAFT_HEAD_DIM)
                        for key in keys
                    ]
                    peak = max(scores)
                    weights = [math.exp(score - peak) for score in scores]
                    mixed.append(
                        sum(
                            weight / sum(weights) * value[kv_head]
                            for weight, value in zip(weights, values)
                        )
                    )
                outputs.append(w[attn + "o_proj.weight"] @ np.concatenate(mixed))
            return outputs

        def swiglu(xs):
            outputs = []
            for row in xs:
                gate = w[prefix + "mlp.gate_proj.weight"] @ row
                up = w[prefix + "mlp.up_proj.weight"] @ row
                outputs.append(
                    w[prefix + "mlp.down_proj.weight"] @ (gate * sigmoid64(gate) * up)
                )
            return outputs

        for name, conv, sublayer in (
            ("input_layernorm", "attention_conv", attention),
            ("post_attention_layernorm", "mlp_conv", swiglu),
        ):
            normed = [norm(row, f"{prefix}{name}.weight") for row in block]
            coefficients = [
                (w[f"{prefix}{conv}.kernel_projection.weight"] @ row).reshape(
                    2, DRAFT_TAPS, HIDDEN // DRAFT_GROUP
                )
                for row in normed
            ]
            base = w[f"{prefix}{conv}.base_kernel"]
            inner = sublayer(convolution(normed, [c[0] for c in coefficients], base[0]))
            added = convolution(inner, [c[1] for c in coefficients], base[1])
            block = [row + out for row, out in zip(block, added)]
    final = [norm(row, "norm.weight") for row in block[1:]]
    logits = np.array([model.lm_head @ row for row in final])
    projected = np.array(
        [w["candidate_selector.hidden_projection.weight"] @ row for row in final]
    )
    return logits, projected


class DraftTest(unittest.TestCase):
    """The draft's lattice against its definition. Measured on this draft,
    relative to the largest logit: the block's own token rows normed as the
    target norms its own move the logits by 0.83, pairs rotated adjacently
    0.98, the taps' kernels in the other order 1.25, target rows of the layer
    before each 0.59, of the same layers after their attention 0.34, the
    target's epsilon in the draft's norms 0.27 and the target's multiplier
    5.3."""

    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        root = Path(cls.directory.name)
        cls.synthetic = SyntheticModel()
        cls.path = cls.synthetic.write(root / "model.gguf")
        cls.draft = SyntheticDraft()
        cls.draft_directory = cls.draft.write(root / "draft")
        _, residuals = forward64(cls.synthetic, TOKENS)
        cls.target_rows = np.concatenate(
            [residuals[layer, 1] for layer in DRAFT_TARGET_LAYERS], axis=1
        )

    def write(self, name, **options):
        out = Path(self.directory.name) / name
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            reference.write_reference(self.path, TOKENS, out, **options)
        return out

    def assert_lattices(self, out, rows=DRAFT_ROWS, target_rows=None):
        description = json.loads((out / "draft.json").read_text())
        self.assertEqual(
            (description["rows"], description["target_layer_ids"]),
            (rows, list(DRAFT_TARGET_LAYERS)),
        )
        self.assertEqual(len(description["blocks"]), len(DRAFT_ANCHORS))
        positions = rows - 1
        for block, anchor in zip(description["blocks"], DRAFT_ANCHORS):
            self.assertEqual(
                (block["position"], block["anchor"]), (anchor, TOKENS[anchor])
            )
            logits, projected = draft64(
                self.synthetic,
                self.draft,
                TOKENS,
                self.target_rows if target_rows is None else target_rows,
                anchor,
                rows,
            )
            scale = np.abs(logits).max()
            ids = np.array(block["candidates"]).reshape(positions, DRAFT_TOP)
            unary = np.array(block["unary"]).reshape(positions, DRAFT_TOP)
            edges = np.array(block["edges"]).reshape(positions, DRAFT_TOP, DRAFT_TOP)
            proposals, taken = [], TOKENS[anchor]
            for position in range(positions):
                order = np.argsort(-logits[position])
                # The 16 most likely tokens, most likely first: the logit that
                # ends them stands clear of the next one.
                self.assertGreater(
                    logits[position][order[DRAFT_TOP - 1]]
                    - logits[position][order[DRAFT_TOP]],
                    10 * DRAFT_TOLERANCE * scale,
                )
                self.assertEqual(set(ids[position]), set(order[:DRAFT_TOP].tolist()))
                np.testing.assert_allclose(
                    unary[position],
                    logits[position][ids[position]],
                    rtol=0,
                    atol=DRAFT_TOLERANCE * scale,
                )
                before = (
                    [TOKENS[anchor]] * DRAFT_TOP if position == 0 else ids[position - 1]
                )
                a = self.draft.tensors["candidate_selector.predecessor_codebook"]
                b = self.draft.tensors["candidate_selector.successor_codebook"]
                expected = np.array(
                    [
                        [(a[p] * projected[position]) @ b[c] for c in ids[position]]
                        for p in before
                    ]
                )
                np.testing.assert_allclose(
                    edges[position],
                    expected,
                    rtol=0,
                    atol=DRAFT_TOLERANCE * np.abs(expected).max(),
                )
                # The chain: the best-scored candidate after the one it took.
                scores = logits[position] + (a[taken] * projected[position]) @ b.T
                best = sorted(ids[position], key=lambda token: -scores[token])
                self.assertGreater(
                    scores[best[0]] - scores[best[1]], 10 * DRAFT_TOLERANCE * scale
                )
                taken = int(best[0])
                proposals.append(taken)
            self.assertEqual(block["proposals"], proposals)

    def test_the_lattice_matches_the_definition_in_float64(self):
        # After the reference's own rows of the target layers, with the head
        # read in slices shorter than the vocabulary, and beside the dump.
        with mock.patch.object(reference, "HEAD_ROWS", 16):
            out = self.write(
                "chain",
                residual_layers=[1],
                draft=self.draft_directory,
                draft_anchors=DRAFT_ANCHORS,
            )
        self.assert_lattices(out)
        self.assertEqual(np.load(out / "residuals.npy").shape[0], 1)
        self.assertEqual(
            json.loads((out / "reference.json").read_text())["residual_layers"], [1]
        )

    def test_a_block_of_other_rows_is_another_lattice(self):
        # Its rows attend the rows after them: fewer rows move every score.
        out = self.write(
            "short",
            draft=self.draft_directory,
            draft_anchors=DRAFT_ANCHORS,
            draft_rows=5,
        )
        self.assert_lattices(out, rows=5)
        short = json.loads((out / "draft.json").read_text())["blocks"][0]["unary"]
        whole = self.write(
            "whole", draft=self.draft_directory, draft_anchors=DRAFT_ANCHORS
        )
        whole = json.loads((whole / "draft.json").read_text())["blocks"][0]["unary"]
        self.assertGreater(
            np.abs(np.array(short) - np.array(whole[: len(short)])).max(), 0.01
        )

    def test_given_context_rows_are_read_in_place_of_the_references(self):
        # Other rows than the model writes, as an engine's captured rows are.
        rng = np.random.default_rng(3)
        rows = (
            self.target_rows + rng.standard_normal(self.target_rows.shape) * 0.05
        ).astype(np.float32)
        path = Path(self.directory.name) / "context.f32"
        rows.astype("<f4").tofile(path)
        out = self.write(
            "context",
            draft=self.draft_directory,
            draft_anchors=DRAFT_ANCHORS,
            draft_context=path,
        )
        self.assert_lattices(out, target_rows=rows.astype(np.float64))
        # The target's forward did not run.
        self.assertEqual([file.name for file in out.iterdir()], ["draft.json"])
        with self.assertRaisesRegex(ValueError, "not whole rows of 72 fp32 values"):
            path.write_bytes(path.read_bytes()[:-4])
            self.write(
                "ragged",
                draft=self.draft_directory,
                draft_anchors=DRAFT_ANCHORS,
                draft_context=path,
            )

    def test_packed_assistant(self):
        root = Path(self.directory.name) / "packed"
        root.mkdir()
        quant = {"quant_method": "fractional_q4", "bits": 4, "group_size": 256}
        config = self.draft.config() | {"quantization_config": quant}
        (root / "config.json").write_text(json.dumps(config))
        scales = np.array([[0.123, 0.456]], "<f2")
        offsets = np.array([[-6.375, -8.75]], "<f2")
        tensors = {
            "fc.weight_packed": ([1, 256], "U8", bytes(range(256))),
            "fc.weight_scale": ([1, 2], "F16", scales.tobytes()),
            "fc.weight_offset": ([1, 2], "F16", offsets.tobytes()),
        }
        fixture_files.write_safetensors(root / "model.safetensors", tensors)
        codes = np.array([[v for i in range(256) for v in (i % 16, i // 16)]])
        values = (codes + offsets.repeat(256, axis=1)) * scales.repeat(256, axis=1)
        draft = reference.DraftCheckpoint(root)
        np.testing.assert_array_equal(draft.tensor("fc.weight"), bfloat(values))
        quant["format"] = None
        (root / "config.json").write_text(json.dumps(config))
        np.testing.assert_array_equal(
            reference.DraftCheckpoint(root).tensor("fc.weight"), bfloat(values)
        )
        del draft.arrays["fc.weight_offset"], draft.dtypes["fc.weight_offset"]
        with self.assertRaisesRegex(ValueError, "fc.weight_offset"):
            draft.tensor("fc.weight")
        quant["group_size"] = 64
        (root / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "unsupported draft quantization"):
            reference.DraftCheckpoint(root)

    def test_a_draft_it_does_not_compute_is_refused_by_name(self):
        root = Path(self.directory.name)
        causal = self.draft.write(
            root / "causal", self.draft.config() | {"is_causal": True}
        )
        single = self.draft.write(
            root / "single", dtypes={"layers.1.mlp.up_proj.weight": "F32"}
        )
        for directory, options, message in (
            (causal, {}, "attend causally"),
            (single, {}, r"layers\.1\.mlp\.up_proj\.weight is F32"),
            (self.draft_directory, {"draft_rows": 1}, "2 or more rows"),
            (self.draft_directory, {"draft_anchors": [0]}, "after the first"),
            (self.draft_directory, {"draft_anchors": [len(TOKENS)]}, "after the first"),
            (
                self.draft_directory,
                {"draft_rows": DRAFT_WINDOW},
                "past the draft's sliding window",
            ),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.write(
                    "refused",
                    **({"draft": directory, "draft_anchors": DRAFT_ANCHORS} | options),
                )


# A PEFT LoRA adapter of the synthetic model: every projection of a sliding
# layer and of a full one, and the head, by their checkpoint names and the
# synthetic model's.
ADAPTER_RANK, ADAPTER_ALPHA = 3, 6.0
ADAPTER_LAYERS = (0, 1)
ADAPTER_MODULES = {
    "self_attn.q_proj": "q",
    "self_attn.gate_proj": "gate",
    "self_attn.k_proj": "k",
    "self_attn.v_proj": "v",
    "self_attn.o_proj": "o",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
ADAPTER_DTYPES = {"F32": "<f4", "F16": "<f2"}


class AdapterTest(unittest.TestCase):
    """The reference with a PEFT LoRA adapter merged, against the float64
    forward of the model whose weights are W + scale B A, the adapter's rows
    the checkpoint's."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.synthetic = SyntheticModel()
        self.path = self.synthetic.write(self.directory / "model.gguf")
        self.rng = np.random.default_rng(23)

    def factors(self, rows, inputs, dtype="F32"):
        """A [r, in] and B [out, r] as a file of dtype holds them, an update
        about as large as the weight it adds to."""
        a = self.rng.standard_normal((ADAPTER_RANK, inputs)) / math.sqrt(inputs)
        b = self.rng.standard_normal((rows, ADAPTER_RANK)) / math.sqrt(inputs)
        if dtype == "BF16":
            return tuple(bfloat16(side)[1].astype(np.float64) for side in (a, b))
        kind = ADAPTER_DTYPES[dtype]
        return tuple(side.astype(kind).astype(np.float64) for side in (a, b))

    def write(
        self, name, modules, dtype="F32", wrapper="base_model.model.", text="", **config
    ):
        """The adapter's directory: modules, name: (A, B), a layer's past the
        text model's prefix and all under PEFT's wrapper, and its config with
        the given keys."""
        directory = self.directory / name
        directory.mkdir()
        tensors = {}
        for module, sides in modules.items():
            stem = wrapper + (module if module == "lm_head" else text + module)
            for side, values in zip("AB", sides):
                if dtype == "BF16":
                    data = bfloat16(values)[0]
                else:
                    data = values.astype(ADAPTER_DTYPES[dtype])
                tensors[f"{stem}.lora_{side}.weight"] = (
                    list(values.shape),
                    dtype,
                    data.tobytes(),
                )
        fixture_files.write_safetensors(
            directory / "adapter_model.safetensors", tensors
        )
        plain = {"peft_type": "LORA", "r": ADAPTER_RANK, "lora_alpha": ADAPTER_ALPHA}
        (directory / "adapter_config.json").write_text(json.dumps(plain | config))
        return directory

    def modules(self, dtype="F32"):
        """Every module of the adapter's layers and the head: its factors by
        its name past the text model's prefix."""
        modules = {
            f"layers.{layer}.{module}": self.factors(
                *self.synthetic.layers[layer][key].shape, dtype
            )
            for layer in ADAPTER_LAYERS
            for module, key in ADAPTER_MODULES.items()
        }
        modules["lm_head"] = self.factors(VOCABULARY, HIDDEN, dtype)
        return modules

    def merged(self, modules, scale):
        """The synthetic model with each module's scale B A added."""
        model = SyntheticModel()
        for name, (a, b) in modules.items():
            if name == "lm_head":
                model.lm_head = model.lm_head + scale * b @ a
                continue
            _, layer, module = name.split(".", 2)
            weights = model.layers[int(layer)]
            weights[ADAPTER_MODULES[module]] = (
                weights[ADAPTER_MODULES[module]] + scale * b @ a
            )
        return model

    def forward(self, model):
        with contextlib.redirect_stderr(io.StringIO()):
            return reference.forward(model, TOKENS).logits

    def assert_close(self, got, expected):
        np.testing.assert_allclose(
            got, expected, rtol=0, atol=TOLERANCE * np.abs(expected).max()
        )

    def test_the_forward_is_the_model_of_w_plus_scale_b_a(self):
        base = forward64(self.synthetic, TOKENS)[0]
        for dtype, wrapper, text, rslora in (
            ("F32", "base_model.model.", "model.language_model.", False),
            ("F16", "base_model.model.", "model.", False),
            ("BF16", "", "", True),
        ):
            with self.subTest(dtype=dtype):
                modules = self.modules(dtype)
                directory = self.write(
                    dtype, modules, dtype, wrapper, text, use_rslora=rslora
                )
                scale = ADAPTER_ALPHA / (
                    math.sqrt(ADAPTER_RANK) if rslora else ADAPTER_RANK
                )
                expected = forward64(self.merged(modules, scale), TOKENS)[0]
                # The adapter is no small change: its model is another one.
                self.assertGreater(
                    np.abs(expected - base).max(), 1000 * TOLERANCE * np.abs(base).max()
                )
                adapted = reference.open_model(self.path, directory)
                self.assert_close(self.forward(adapted), expected)
                self.assertEqual(adapted.describe()["lora_scale"], scale)

    def test_a_module_s_update_moves_its_own_rows_alone(self):
        # The queries' and the keys' rows are the checkpoint's, which the GGUF
        # stores in adjacent pairs; the gates' follow no head's pairs.
        for module in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.gate_proj"):
            with self.subTest(module=module):
                shape = self.synthetic.layers[2][ADAPTER_MODULES[module]].shape
                modules = {f"layers.2.{module}": self.factors(*shape)}
                directory = self.write(module, modules)
                scale = ADAPTER_ALPHA / ADAPTER_RANK
                expected = forward64(self.merged(modules, scale), TOKENS)[0]
                self.assert_close(
                    self.forward(reference.open_model(self.path, directory)), expected
                )

    def test_a_checkpoint_takes_the_adapter_as_its_converted_gguf(self):
        synthetic = SyntheticCheckpoint("bf16")
        checkpoint = synthetic.write(self.directory / "checkpoint")
        converted = synthetic.write_gguf(self.directory / "converted.gguf")
        rows = HEADS * HEAD_DIM
        modules = {
            "model.language_model.layers.0.self_attn.q_proj": self.factors(
                rows, CHECKPOINT_HIDDEN
            ),
            "model.language_model.layers.2.mlp.down_proj": self.factors(
                CHECKPOINT_HIDDEN, CHECKPOINT_INTERMEDIATE
            ),
            "lm_head": self.factors(CHECKPOINT_VOCABULARY, CHECKPOINT_HIDDEN),
        }
        directory = self.write("checkpoint-adapter", modules)
        tokens = np.array([3, 17, 0, 36, 5, 5, 22, 9, 30, 1, 14, 28, 7, 39])
        with contextlib.redirect_stderr(io.StringIO()):
            ran, expected, base = (
                reference.forward(model, tokens).logits
                for model in (
                    reference.open_model(checkpoint, directory),
                    reference.open_model(converted, directory),
                    reference.open_model(converted),
                )
            )
        self.assert_close(ran, expected)
        self.assertGreater(
            np.abs(expected - base).max(), 1000 * TOLERANCE * np.abs(base).max()
        )

    def test_what_the_merge_does_not_apply_is_refused_by_name(self):
        q = self.factors(HEADS * HEAD_DIM, HIDDEN)
        for name, modules, config, error in (
            (
                "norm",
                {"layers.0.self_attn.q_norm": q},
                {},
                r"holds .*q_norm.*no module's",
            ),
            (
                "layer",
                {f"layers.{LAYERS}.self_attn.q_proj": q},
                {},
                "no module's A or B",
            ),
            (
                "vision",
                {"model.vision_tower.layers.0.attn.q_proj": q},
                {},
                "vision_tower",
            ),
            # The FFN's gate under the attention's name is not its shape.
            (
                "gate",
                {"layers.0.self_attn.gate_proj": self.factors(INTERMEDIATE, HIDDEN)},
                {},
                r"layers\.0\.self_attn\.gate_proj of 40 x 24, not its projection's",
            ),
            (
                "dora",
                {"layers.0.self_attn.q_proj": q},
                {"use_dora": True},
                "sets use_dora",
            ),
            (
                "ranks",
                {"layers.0.self_attn.q_proj": q},
                {"rank_pattern": {"q_proj": 2}},
                "sets rank_pattern",
            ),
            (
                "kind",
                {"layers.0.self_attn.q_proj": q},
                {"peft_type": "LOHA"},
                "LOHA adapter",
            ),
            ("rank", {"layers.0.self_attn.q_proj": q}, {"r": 4}, "not of rank 4"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, error):
                adapted = reference.open_model(
                    self.path, self.write(name, modules, **config)
                )
                adapted.weight(0, "attn_gate")
        directory = self.write("lone", {"layers.0.self_attn.q_proj": q})
        tensors = {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": (
                list(q[0].shape),
                "F32",
                q[0].astype("<f4").tobytes(),
            )
        }
        fixture_files.write_safetensors(
            directory / "adapter_model.safetensors", tensors
        )
        with self.assertRaisesRegex(
            ValueError, "one of layers.0.self_attn.q_proj's A and B"
        ):
            reference.open_model(self.path, directory)

    def test_the_dump_names_its_adapter(self):
        directory = self.write("dumped", {"lm_head": self.factors(VOCABULARY, HIDDEN)})
        out = self.directory / "reference"
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            reference.write_reference(self.path, TOKENS, out, records=2, lora=directory)
        description = json.loads((out / "reference.json").read_text())
        self.assertEqual(description["lora"], str(directory.absolute()))
        self.assertEqual(description["lora_modules"], ["lm_head"])
        # A draft proposes with the head as stored, which the merged model
        # no longer has.
        with self.assertRaisesRegex(ValueError, "without --draft"):
            reference.write_reference(
                self.path, TOKENS, out, lora=directory, draft=self.directory
            )


if __name__ == "__main__":
    unittest.main()
