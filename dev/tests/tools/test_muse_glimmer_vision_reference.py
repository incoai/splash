"""The Muse Glimmer 1.5 vision reference against the model's definition.

A small tower is written here in the checkpoint's own terms and run in
float64 as the reference implementation runs it, step by step: the
processor's patches with the frame expanded over the temporal patch, the
position table's corners and their validity as grid_sample's zero padding
gives them, the rows reordered into windows of the table's side and back,
positions flipped to (column, row) and counted from 1, half-split rotation,
attention over each layer's segments, the merge's gather and its
channel-major view, the adapter's two GELUs and the projection. The mmproj the
test writes of it holds those values as the projector's converter stores them
(q and k rows in adjacent pairs, the patch embedding one tensor a temporal
frame, the blocks' matrices Q4_1 and Q8_0 where the published projector has
them, the projector BF16), so that the reference's reading of each is tested
too. None of the reference's own arithmetic is used on this side.
"""

import io
import json
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from gguf import GGMLQuantizationType, quants

from dev.tests import fixture_files
from dev.tests.engine.run_vision_preparation import muse_fixture
from dev.tools import vision_reference as reference

F32 = GGMLQuantizationType.F32
BF16 = GGMLQuantizationType.BF16
Q4_1 = GGMLQuantizationType.Q4_1
Q8_0 = GGMLQuantizationType.Q8_0

# The synthetic tower: the published one's patch, merge and temporal patch,
# 5 blocks (the last two full: the fourth and the last), heads of 32, and a
# 4 x 4 position table, so windows of 4 x 4 patches. Its widths are no
# release's, so nothing the reference takes from the header is a constant in
# it.
DEPTH, HIDDEN, HEADS, INTERMEDIATE, SIDE = 5, 64, 2, 96, 4
PATCH, MERGE, TEMPORAL = 14, 2, 2
PROJECTOR, OUTPUT = 48, 40
EPSILON = 1e-5
THETA = 10000.0
# The blocks' matrices as the published projector stores them.
TYPES = {
    "attn_q": Q4_1,
    "attn_k": Q4_1,
    "attn_v": Q8_0,
    "attn_out": Q4_1,
    "ffn_up": Q4_1,
    "ffn_down": Q8_0,
}
# Grids in patches: one window smaller than the table; the table's own side;
# more patches than the table on both sides, windows cut at the right and
# bottom edges; fewer rows and more columns, and the transpose, past the
# table's side, where 1.0's transposed sampling of the table differs.
GRIDS = ((2, 2), (4, 4), (6, 10), (2, 6), (10, 2))
# A video's temporal groups' grids: sides multiples of a pooled merged patch,
# 4 patches; whole and cut windows (of SIDE), and one unit.
VIDEO_GRIDS = ((4, 4), (8, 12), (4, 8), (12, 4))
# fp32 rounding through the five blocks leaves the embeddings within 8e-7 of
# the float64 forward, relative to its largest value, where a convention
# gotten wrong (1.0's transposed sampling of the position table, clamped
# position taps, rotation rows and columns swapped, windows of half or twice
# the side or none, the merge spatial-major, no GELU after the adapter's
# second matrix, q's and k's rows read as stored) moves them by 0.04 to 1.4
# of it on the non-square grids (test_conventions_count): the bound sits
# between.
TOLERANCE = 1e-5


def header():
    return {
        "general.architecture": "clip",
        "general.type": "mmproj",
        "clip.has_vision_encoder": True,
        "clip.vision.projection_dim": OUTPUT,
        "clip.vision.image_size": SIDE * PATCH * MERGE,
        "clip.vision.patch_size": PATCH,
        "clip.vision.embedding_length": HIDDEN,
        "clip.vision.feed_forward_length": INTERMEDIATE,
        "clip.vision.block_count": DEPTH,
        "clip.vision.attention.head_count": HEADS,
        "clip.vision.attention.layer_norm_epsilon": EPSILON,
        "clip.vision.image_mean": [0.5, 0.5, 0.5],
        "clip.vision.image_std": [0.5, 0.5, 0.5],
        "clip.vision.spatial_merge_size": MERGE,
        "clip.vision.projector_type": "muse-glimmer-1.5",
        "clip.use_gelu": True,
    }


def adjacent_pairs(rows, heads):
    """A q or k projection's rows, or its bias, as the converter stores them:
    within each head, row 2j is the checkpoint's row j and row 2j + 1 its row
    half + j."""
    dim = rows.shape[0] // heads
    stored = np.empty_like(rows)
    for head in range(heads):
        for j in range(dim // 2):
            stored[head * dim + 2 * j] = rows[head * dim + j]
            stored[head * dim + 2 * j + 1] = rows[head * dim + dim // 2 + j]
    return stored


def gelu(x):
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def layer_norm(x, weight, bias):
    mean = x.mean(axis=-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + EPSILON) * weight + bias


class SyntheticTower:
    """Random weights as the checkpoint holds them, each [out, in], in
    float64, the values its mmproj stores, and that mmproj."""

    def __init__(self, seed=11):
        self.rng = np.random.default_rng(seed)
        self.patch = self.single(self.normal(HIDDEN, TEMPORAL * 3 * PATCH * PATCH))
        self.table = self.single(self.normal(SIDE * SIDE, HIDDEN, scale=0.7))
        self.pre = self.norm()
        self.post = self.norm()
        self.blocks = [self.block() for _ in range(DEPTH)]
        self.fc1 = self.bfloat(self.normal(PROJECTOR, HIDDEN * MERGE * MERGE))
        self.fc2 = self.bfloat(self.normal(PROJECTOR, PROJECTOR))
        self.projection = self.bfloat(self.normal(OUTPUT, PROJECTOR))

    def normal(self, *shape, scale=None):
        scale = 1 / math.sqrt(shape[-1]) if scale is None else scale
        return self.rng.standard_normal(shape) * scale

    @staticmethod
    def single(values):
        """The values an F32 tensor holds of these."""
        return values.astype(np.float32).astype(np.float64)

    @staticmethod
    def bfloat(values):
        """The values a BF16 tensor holds of these: their fp32 bits' top half."""
        bits = values.astype(np.float32).view(np.uint32) & 0xFFFF0000
        return bits.view(np.float32).astype(np.float64)

    @staticmethod
    def quantized(values, kind):
        """The values a Q4_1 or Q8_0 tensor of these holds, as the format's
        own dequantization reads them back. A tensor quantizes each row by
        itself, so its rows' order is the stored tensor's to choose."""
        raw = quants.quantize(values.astype(np.float32), kind)
        return quants.dequantize(raw, kind).astype(np.float64)

    def norm(self):
        return (
            self.single(1 + self.normal(HIDDEN, scale=0.2)),
            self.single(self.normal(HIDDEN, scale=0.1)),
        )

    def block(self):
        # Each matrix's values before quantization, which the mmproj quantizes
        # (write), and the values it then holds, which the forward reads.
        sizes = {
            "attn_q": (HIDDEN, HIDDEN),
            "attn_k": (HIDDEN, HIDDEN),
            "attn_v": (HIDDEN, HIDDEN),
            "attn_out": (HIDDEN, HIDDEN),
            "ffn_up": (INTERMEDIATE, HIDDEN),
            "ffn_down": (HIDDEN, INTERMEDIATE),
        }
        source = {name: self.normal(*shape) for name, shape in sizes.items()}
        return {
            "ln1": self.norm(),
            "ln2": self.norm(),
            "source": source,
            **{
                name: self.quantized(values, TYPES[name])
                for name, values in source.items()
            },
            "bias": {
                name: self.single(self.normal(rows, scale=0.1))
                for name, rows in (
                    ("attn_q", HIDDEN),
                    ("attn_k", HIDDEN),
                    ("attn_v", HIDDEN),
                    ("attn_out", HIDDEN),
                    ("ffn_up", INTERMEDIATE),
                    ("ffn_down", HIDDEN),
                )
            },
        }

    def write(self, path: Path, projector="muse-glimmer-1.5") -> Path:
        """The mmproj the projector's converter writes of the checkpoint: q
        and k rows in adjacent pairs, the patch embedding [hidden][channel]
        [row][col] a temporal frame, each matrix [in, out]."""
        tensors = []

        def add(name, values, kind):
            shape = list(values.shape[::-1])
            if kind in (Q4_1, Q8_0):
                data = quants.quantize(values.astype(np.float32), kind).tobytes()
            elif kind == BF16:
                data = (
                    (values.astype(np.float32).view(np.uint32) >> 16)
                    .astype("<u2")
                    .tobytes()
                )
            else:
                data = values.astype("<f4").tobytes()
            tensors.append((name, shape, kind, data))

        frames = self.patch.reshape(HIDDEN, TEMPORAL, 3, PATCH, PATCH)
        add("v.patch_embd.weight", frames[:, 0], F32)
        add("v.patch_embd.weight.1", frames[:, 1], F32)
        add("v.position_embd.weight", self.table, F32)
        for name, (weight, bias) in (("v.pre_ln", self.pre), ("v.post_ln", self.post)):
            add(name + ".weight", weight, F32)
            add(name + ".bias", bias, F32)
        for index, block in enumerate(self.blocks):
            prefix = f"v.blk.{index}."
            for name in ("ln1", "ln2"):
                add(prefix + name + ".weight", block[name][0], F32)
                add(prefix + name + ".bias", block[name][1], F32)
            for name, kind in TYPES.items():
                weight, bias = block["source"][name], block["bias"][name]
                if name in ("attn_q", "attn_k"):
                    weight, bias = (
                        adjacent_pairs(weight, HEADS),
                        adjacent_pairs(bias, HEADS),
                    )
                add(prefix + name + ".weight", weight, kind)
                add(prefix + name + ".bias", bias, F32)
        add("mm.0.weight", self.fc1, BF16)
        add("mm.1.weight", self.fc2, BF16)
        add("mm.2.weight", self.projection, BF16)
        metadata = header() | {"clip.vision.projector_type": projector}
        return fixture_files.write_gguf(path, metadata, tensors)


def image(grid_h, grid_w, seed=3):
    return np.random.default_rng(seed).integers(
        0, 256, (grid_h * PATCH, grid_w * PATCH, 3), dtype=np.uint8
    )


def video_group(grid_h, grid_w):
    """A video's temporal group: two different frames, (2, H, W, 3)."""
    return np.stack([image(grid_h, grid_w, 3), image(grid_h, grid_w, 4)])


def window_index(grid_h, grid_w, window):
    """get_vision_window_index for one image, spatial_merge_size 1: the grid
    padded past each side by window - side % window (a whole window more
    where it divides), windows row-major, rows row-major within each, the
    padding dropped; and each window's length, the empty ones' dropped."""
    index = np.arange(grid_h * grid_w).reshape(grid_h, grid_w)
    pad_h, pad_w = window - grid_h % window, window - grid_w % window
    padded = np.pad(index, ((0, pad_h), (0, pad_w)), constant_values=-100)
    rows_h, rows_w = padded.shape[0] // window, padded.shape[1] // window
    padded = padded.reshape(rows_h, window, rows_w, window).transpose(0, 2, 1, 3)
    padded = padded.reshape(rows_h * rows_w, window * window)
    lengths = (padded != -100).sum(axis=1)
    order = padded.reshape(-1)
    return order[order != -100], [int(n) for n in lengths if n]


def forward(
    tower,
    pixels,
    *,
    sampling="ij",
    padding="zeros",
    flip=True,
    window=SIDE,
    windows=True,
    merge="channel",
    gelu_after_fc2=True,
    normed=True,
    swap_frames=False,
    pool="blocks",
):
    """The reference implementation's forward of one image, or of a video's
    temporal group of two frames, (2, H, W, 3), in float64, with one of its
    conventions changed by a keyword (test_conventions_count)."""
    frames = pixels if pixels.ndim == 4 else pixels[None]
    video = pixels.ndim == 4
    grid_h, grid_w = frames.shape[1] // PATCH, frames.shape[2] // PATCH
    tokens = grid_h * grid_w
    # The processor: rescale, normalize, patches (frame, channel, row, col)
    # of its frames, an image's one expanded over the temporal patch.
    values = (frames.astype(np.float64) / 255.0 - 0.5) / 0.5
    patches = values.transpose(0, 3, 1, 2).reshape(
        len(frames), 3, grid_h, PATCH, grid_w, PATCH
    )
    patches = patches.transpose(2, 4, 0, 1, 3, 5)
    if swap_frames:
        patches = patches[:, :, ::-1]
    patches = np.broadcast_to(patches, (grid_h, grid_w, TEMPORAL, 3, PATCH, PATCH))
    x = patches.reshape(tokens, -1) @ tower.patch.T

    # The position table's four corners about each patch's centre, as
    # grid_sample samples it without aligned corners.
    def axis(size):
        grid = (np.arange(size) + 0.5) * (SIDE / size) - 0.5
        lower = np.floor(grid).astype(int)
        return lower, grid - lower

    # 1.5 (use_ij_pos_encoding) samples it over the patches' own rows and
    # columns; 1.0 over a grid of the sides swapped ("xy"), laid over the
    # patches in raster order.
    sampled_h, sampled_w = (grid_h, grid_w) if sampling == "ij" else (grid_w, grid_h)
    (h_lower, h_fraction), (w_lower, w_fraction) = axis(sampled_h), axis(sampled_w)
    position = np.zeros((tokens, HIDDEN))
    for token in range(tokens):
        row, col = divmod(token, sampled_w)
        for dh, wh in ((0, 1 - h_fraction[row]), (1, h_fraction[row])):
            for dw, ww in ((0, 1 - w_fraction[col]), (1, w_fraction[col])):
                r, c = h_lower[row] + dh, w_lower[col] + dw
                inside = 0 <= r < SIDE and 0 <= c < SIDE
                if padding == "zeros" and not inside:
                    continue
                r, c = min(max(r, 0), SIDE - 1), min(max(c, 0), SIDE - 1)
                position[token] += wh * ww * tower.table[r * SIDE + c]
    x = layer_norm(x + position, *tower.pre)

    order, lengths = window_index(grid_h, grid_w, window)
    x = x[order]
    rows, cols = np.divmod(np.arange(tokens), grid_w)
    first, second = (cols, rows) if flip else (rows, cols)
    # Counted from 1, which no score sees: rotations by positions shifted
    # alike leave every q.k as it was.
    first, second = (first + 1)[order], (second + 1)[order]
    head = HIDDEN // HEADS
    inverse = 1.0 / THETA ** (np.arange(0, head // 2, 2) / (head // 2))
    angles = np.concatenate(
        [np.outer(first, inverse), np.outer(second, inverse)] * 2, axis=1
    )
    cos, sin = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]

    def rotate(v):
        return (
            v * cos
            + np.concatenate([-v[..., head // 2 :], v[..., : head // 2]], axis=-1) * sin
        )

    segments = {"full": [tokens], "window": lengths}
    for index, block in enumerate(tower.blocks):
        kind = (
            "full"
            if (index + 1) % 4 == 0 or index == DEPTH - 1 or not windows
            else "window"
        )
        bias = block["bias"]
        normalized = layer_norm(x, *block["ln1"])
        q = rotate(
            (normalized @ block["attn_q"].T + bias["attn_q"]).reshape(
                tokens, HEADS, head
            )
        )
        k = rotate(
            (normalized @ block["attn_k"].T + bias["attn_k"]).reshape(
                tokens, HEADS, head
            )
        )
        v = (normalized @ block["attn_v"].T + bias["attn_v"]).reshape(
            tokens, HEADS, head
        )
        context = np.zeros_like(v)
        start = 0
        for length in segments[kind]:
            span = slice(start, start + length)
            for h in range(HEADS):
                scores = q[span, h] @ k[span, h].T / math.sqrt(head)
                weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
                context[span, h] = (
                    weights / weights.sum(axis=-1, keepdims=True) @ v[span, h]
                )
            start += length
        x = x + context.reshape(tokens, HIDDEN) @ block["attn_out"].T + bias["attn_out"]
        up = gelu(layer_norm(x, *block["ln2"]) @ block["ffn_up"].T + bias["ffn_up"])
        x = x + up @ block["ffn_down"].T + bias["ffn_down"]
    x = layer_norm(x[np.argsort(order)], *tower.post)
    if video:
        # get_video_features' pool: the mean of each 2 x 2 block of the
        # raster grid (or, changed, of each run of 4 patches along a row).
        if pool == "blocks":
            x = x.reshape(grid_h // 2, 2, grid_w // 2, 2, HIDDEN).mean(axis=(1, 3))
            grid_h, grid_w = grid_h // 2, grid_w // 2
        else:
            x = x.reshape(grid_h, grid_w // 4, 4, HIDDEN).mean(axis=2)
            grid_w //= 4
        x = x.reshape(-1, HIDDEN)
        tokens = grid_h * grid_w

    # The merge: each 2 x 2 unit's rows gathered, then viewed channel-major.
    gather = (
        np.arange(tokens).reshape(grid_h // 2, 2, grid_w // 2, 2).transpose(0, 2, 1, 3)
    )
    units = x[gather.reshape(-1)].reshape(tokens // 4, 4, HIDDEN)
    units = units.transpose(0, 2, 1) if merge == "channel" else units
    hidden = gelu(units.reshape(tokens // 4, 4 * HIDDEN) @ tower.fc1.T) @ tower.fc2.T
    embeddings = (gelu(hidden) if gelu_after_fc2 else hidden) @ tower.projection.T
    if normed:
        embeddings = embeddings / np.sqrt(
            (embeddings**2).mean(axis=-1, keepdims=True) + 1e-5
        )
    return embeddings


def relative(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


class MuseGlimmerVisionReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tower = SyntheticTower()
        cls.directory = TemporaryDirectory()
        cls.mmproj = cls.tower.write(Path(cls.directory.name) / "mmproj.gguf")
        cls.geometry, cls.weights = reference.muse_glimmer_weights(cls.mmproj)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def encode(self, pixels, normed=True):
        return reference.encode_muse_glimmer(
            self.geometry, self.weights, pixels, normed
        )

    def test_reads_the_header(self):
        self.assertEqual(
            self.geometry,
            reference.MuseGlimmerTower(
                depth=DEPTH, heads=HEADS, patch=PATCH, merge=MERGE, side=SIDE
            ),
        )

    def test_q4_1_values_are_the_formats(self):
        values = np.random.default_rng(2).standard_normal((3, 64)).astype(np.float32)
        raw = quants.quantize(values, Q4_1)
        np.testing.assert_array_equal(
            reference.dequantize_q4_1(raw.reshape(-1)).reshape(3, 64),
            quants.dequantize(raw, Q4_1),
        )

    def test_reads_the_converters_rows_back(self):
        block = self.tower.blocks[1]
        for name in ("attn_q", "attn_k", "attn_v", "ffn_down"):
            np.testing.assert_array_equal(
                self.weights[f"v.blk.1.{name}.weight"], block[name]
            )
            np.testing.assert_array_equal(
                self.weights[f"v.blk.1.{name}.bias"], block["bias"][name]
            )
        np.testing.assert_array_equal(
            self.weights["v.patch_embd.weight"], self.tower.patch
        )

    def test_matches_the_definition(self):
        for grid in GRIDS:
            pixels = image(*grid)
            with self.subTest(grid=grid):
                self.assertLess(
                    relative(self.encode(pixels), forward(self.tower, pixels)),
                    TOLERANCE,
                )

    def test_matches_the_definition_for_a_video_group(self):
        for grid in VIDEO_GRIDS:
            pixels = video_group(*grid)
            with self.subTest(grid=grid):
                encoded = self.encode(pixels)
                self.assertEqual(encoded.shape, (grid[0] * grid[1] // 16, OUTPUT))
                self.assertLess(
                    relative(encoded, forward(self.tower, pixels)), TOLERANCE
                )

    def test_a_video_groups_conventions_count(self):
        """The frames' order and the pool's 2 x 2 blocks each move a video
        group's forward past the tolerance, and an image of the group's first
        frame is another forward again."""
        for grid in ((8, 8), (4, 8)):
            pixels = video_group(*grid)
            ours = self.encode(pixels)
            for change in ({"swap_frames": True}, {"pool": "row"}):
                with self.subTest(grid=grid, change=change):
                    self.assertGreater(
                        relative(ours, forward(self.tower, pixels, **change)),
                        100 * TOLERANCE,
                    )
        pixels = video_group(8, 8)
        self.assertGreater(
            relative(
                self.encode(pixels), self.encode(np.stack([pixels[0], pixels[0]]))
            ),
            100 * TOLERANCE,
        )

    def test_leaves_the_text_norm_out_unless_asked(self):
        pixels = image(6, 10)
        self.assertLess(
            relative(
                self.encode(pixels, normed=False),
                forward(self.tower, pixels, normed=False),
            ),
            TOLERANCE,
        )

    def test_conventions_count(self):
        """Each convention changed alone moves the forward past the
        tolerance on the grids that take it, so the test above holds the
        reference to every one of them."""
        for grid in ((6, 10), (2, 6), (10, 2)):
            pixels = image(*grid)
            ours = self.encode(pixels)
            for change in (
                {"sampling": "xy"},
                {"padding": "clamp"},
                {"flip": False},
                {"window": SIDE // 2},
                {"window": SIDE * 2},
                {"windows": False},
                {"merge": "spatial"},
                {"gelu_after_fc2": False},
            ):
                with self.subTest(grid=grid, change=change):
                    self.assertGreater(
                        relative(ours, forward(self.tower, pixels, **change)),
                        100 * TOLERANCE,
                    )

    def test_stored_pairs_are_not_half_split(self):
        """Read without moving q's and k's rows back, the tower rotates the
        wrong pairs."""
        weights = dict(self.weights)
        for block in range(DEPTH):
            for name in ("attn_q", "attn_k"):
                for part in ("weight", "bias"):
                    key = f"v.blk.{block}.{name}.{part}"
                    weights[key] = adjacent_pairs(weights[key], HEADS)
        pixels = image(6, 10)
        moved = reference.encode_muse_glimmer(self.geometry, weights, pixels, True)
        self.assertGreater(
            relative(moved, forward(self.tower, pixels)), 100 * TOLERANCE
        )

    def test_bf16_rounds_to_the_nearest_even(self):
        values = np.array(
            [1 + 2**-8, 1 + 3 * 2**-8, 1 + 2**-7 + 2**-9, -(1 + 2**-8)], np.float32
        )
        np.testing.assert_array_equal(
            reference.bf16(values), np.array([1, 1 + 2**-6, 1 + 2**-7, -1], np.float32)
        )

    def test_its_bf16_run_stores_bf16_values(self):
        """The tower's bf16 run ends in bf16 values, near the fp32 run's on
        this tower, whose rows' norms are alike."""
        pixels = image(6, 10)
        run = reference.encode_muse_glimmer(
            self.geometry, self.weights, pixels, bf16_run=True
        )
        np.testing.assert_array_equal(run, reference.bf16(run))
        relative, worst = reference.parity(run, self.encode(pixels, normed=False))
        self.assertGreater(relative, 1e-4)
        self.assertLess(max(relative, worst), 0.05)

    def test_refuses_another_projector(self):
        with TemporaryDirectory() as directory:
            path = self.tower.write(
                Path(directory) / "mmproj.gguf", projector="muse-glimmer"
            )
            with self.assertRaisesRegex(ValueError, "muse-glimmer-1.5"):
                reference.muse_glimmer_weights(path)

    def test_checkpoint_weights_and_fixture_selection(self):
        # The independent writer produces a packed checkpoint equivalent
        # to the two-frame projector and dense checkpoints in both namespaces.
        family = "muse-glimmer-1.5-30b"
        config = dict(
            model_type="muse_glimmer_vision",
            num_hidden_layers=2,
            num_attention_heads=2,
            patch_size=2,
            merge_size=2,
            pos_emb_height=2,
        )
        with TemporaryDirectory() as tmp:
            for source in ("gguf", "int4", "bf16", "mlx"):
                root = Path(tmp) / source
                vision = root / "vision"
                vision.mkdir(parents=True)
                muse_fixture(vision, checkpoint=None if source == "gguf" else source)
                kind = "gguf" if source == "gguf" else "safetensors"
                (root / "model.json").write_text(
                    json.dumps(dict(family=family, vision_format=kind))
                )
                (root / "config.json").write_text(
                    json.dumps(dict(vision_config=config))
                )
                suffix = "-bf16" if source in ("bf16", "mlx") else ""
                self.assertEqual(reference.fixture_family(root), family + suffix)
                geometry, values = reference.load_model(root)
                if source in ("gguf", "bf16"):
                    expected = values
                    shape = geometry
                else:
                    self.assertEqual(shape, geometry)
                    self.assertEqual(expected.keys(), values.keys())
                    for name in expected:
                        np.testing.assert_array_equal(
                            values[name], expected[name], err_msg=name
                        )
            (root / "model.json").write_text(json.dumps(dict(vision_format="none")))
            self.assertEqual(reference.fixture_family(root), "")

    def test_writes_a_parity_fixture(self):
        with TemporaryDirectory() as directory:
            root, out = Path(directory) / "model", Path(directory) / "fixture"
            (root / "vision").mkdir(parents=True)
            (root / "vision" / "mmproj.gguf").write_bytes(self.mmproj.read_bytes())
            config = {
                "text_config": {"hidden_size": OUTPUT},
                "vision_config": {"model_type": "muse_glimmer_vision"},
            }
            (root / "config.json").write_text(json.dumps(config))
            # The engine's errors on the fixture this one replaces, which it
            # removes.
            out.mkdir()
            (out / "engine_errors.txt").write_text("0.0276 0.124\n")
            with redirect_stdout(io.StringIO()) as printed:
                reference.write_fixture(root, out, 6 * PATCH, 10 * PATCH)
            self.assertIn(
                "measure the engine's errors on this one again", printed.getvalue()
            )
            self.assertEqual((out / "grid.txt").read_text(), "6 10\n")
            pixels = np.frombuffer((out / "pixels.bin").read_bytes(), np.uint8).reshape(
                6 * PATCH, 10 * PATCH, 3
            )
            expected = np.frombuffer(
                (out / "expected_fp32.bin").read_bytes(), np.float32
            ).reshape(15, OUTPUT)
            self.assertLess(
                relative(expected, forward(self.tower, pixels, normed=False)), TOLERANCE
            )
            # Its three files: the fixture's bars are the engine's own errors
            # on it (engine_errors.txt), which only a Metal run measures, and
            # those on the fixture it replaced are gone.
            self.assertEqual(
                sorted(path.name for path in out.iterdir()),
                ["expected_fp32.bin", "grid.txt", "pixels.bin"],
            )

    def test_writes_a_video_groups_parity_fixture(self):
        with TemporaryDirectory() as directory:
            root, out = Path(directory) / "model", Path(directory) / "fixture"
            (root / "vision").mkdir(parents=True)
            (root / "vision" / "mmproj.gguf").write_bytes(self.mmproj.read_bytes())
            config = {
                "text_config": {"hidden_size": OUTPUT},
                "vision_config": {"model_type": "muse_glimmer_vision"},
            }
            (root / "config.json").write_text(json.dumps(config))
            reference.write_fixture(root, out, 8 * PATCH, 12 * PATCH, video=True)
            self.assertEqual((out / "grid.txt").read_text(), "8 12 2\n")
            pixels = np.frombuffer((out / "pixels.bin").read_bytes(), np.uint8).reshape(
                2, 8 * PATCH, 12 * PATCH, 3
            )
            self.assertFalse(np.array_equal(pixels[0], pixels[1]))
            expected = np.frombuffer(
                (out / "expected_fp32.bin").read_bytes(), np.float32
            ).reshape(6, OUTPUT)
            self.assertLess(
                relative(expected, forward(self.tower, pixels, normed=False)), TOLERANCE
            )


if __name__ == "__main__":
    unittest.main()
