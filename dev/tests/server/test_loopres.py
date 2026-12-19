import json
import struct
import tempfile
import unittest
from pathlib import Path

from install.models import ModelError
from server import loopres, serve_options

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SABI = FIXTURES / "loopres-adapter"
QWEN4 = FIXTURES / "loop-adapter"

# The router's tensors, every one BF16 of the shape it reads.
GOOD = {name: ("BF16", shape) for name, shape in loopres.TENSORS.items()}


def write_safetensors(path, tensors):
    """A safetensors file holding tensors, name -> (dtype, shape): its header
    then each tensor's zeroed data, at the offsets the header names."""
    header, start, data = {}, 0, b""
    for name, (dtype, shape) in tensors.items():
        size = 2 if dtype == "BF16" else 4
        bytes_ = size
        for extent in shape:
            bytes_ *= extent
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, start + bytes_]}
        start += bytes_
        data += bytes(bytes_)
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


class LoopResAdapterTest(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.folder = Path(self.directory) / "loopres-adapter"
        self.folder.mkdir()
        (self.folder / loopres.MANIFEST).write_text((SABI / loopres.MANIFEST).read_text())
        self.weights = self.folder / loopres.WEIGHTS

    def adapter(self, manifest=None, tensors=None):
        """The adapter folder as its manifest and weights name them, with a
        test's replacements."""
        if manifest is not None:
            (self.folder / loopres.MANIFEST).write_text(json.dumps(manifest))
        write_safetensors(self.weights, tensors or GOOD)
        return self.folder

    def test_the_released_adapter_validates(self):
        """Sabi-Noema-1.5's manifest, as its authors release it, serves: it
        names the loop this release runs, and its inert keys (its LoRA ranks
        of zero, its state policy, its anchor and cache settings) do not
        refuse it."""
        folder = self.adapter()
        self.assertEqual(loopres.passes(folder), 2)
        self.assertEqual(loopres.validate(folder), 2)

    def test_a_manifest_without_its_inert_keys_serves_too(self):
        """Only the values the engine implements are read: a manifest that
        leaves the authors' inert keys out serves the same loop."""
        manifest = json.loads((SABI / loopres.MANIFEST).read_text())
        for key in (
            "state_policy",
            "kv_policy",
            "loopres_seq_prior",
            "use_parcae_anchor",
            "anchor_init",
            "pass_gate_init",
            "mixer_bottleneck",
            "lpt_local_window",
            "index_cache_k",
            "index_cache_sink",
            "index_cache_local",
            "xkv_rank",
            "lora_alpha",
            "lora_dropout",
            "lora_targets",
            "attn_implementation",
            "unfreeze_core",
            "unfreeze_coda",
            "coda_lora_alpha",
        ):
            manifest.pop(key, None)
        self.assertEqual(loopres.validate(self.adapter(manifest=manifest)), 2)

    def test_a_manifest_that_asks_for_anything_else_is_refused(self):
        """Each value the engine implements is required: a manifest naming
        another loop, span, granularity, window, prelude, exit, query rank,
        heads or LoRA, or another state policy, is refused naming the key."""
        for key, value in (
            ("loop_start", 15),
            ("loop_end", 44),
            ("num_loops", 3),
            ("loopres_granularity", "block"),
            ("loopres_window", 3),
            ("loopres_include_prelude", False),
            ("loopres_exit_attn", False),
            ("loopres_query_rank", 64),
            ("loopres_num_heads", 4),
            ("lora_rank", 8),
            ("gate_lora_rank", 4),
            ("coda_lora_rank", 4),
            ("per_pass_lora", True),
            ("state_policy", "a_split"),
            ("state_policy", "a_full"),
            ("max_loops", 1),
        ):
            with self.subTest(key=key):
                manifest = json.loads((SABI / loopres.MANIFEST).read_text())
                manifest[key] = value
                folder = self.adapter(manifest=manifest)
                with self.assertRaises(ModelError) as caught:
                    loopres.validate(folder)
                self.assertIn(key, str(caught.exception))

    def test_a_window_not_under_max_loops_is_refused(self):
        """The engine reads an absent max_loops as 2 * num_loops - 1 and
        refuses a window that is not under it; the precheck agrees."""
        manifest = json.loads((SABI / loopres.MANIFEST).read_text())
        manifest["max_loops"] = 2
        manifest["loopres_window"] = 2
        with self.assertRaises(ModelError) as caught:
            loopres.validate(self.adapter(manifest=manifest))
        self.assertIn("max_loops", str(caught.exception))
        manifest.pop("max_loops")
        self.assertEqual(loopres.validate(self.adapter(manifest=manifest)), 2)

    def test_weights_the_router_would_not_read_whole_are_refused(self):
        """The router reads each of its 23 named tensors, BF16 of an exact
        shape: one the folder leaves out, shapes another way, holds in
        another type, or holds beside them a tensor it does not read, is
        refused naming the tensor."""
        for name, tensors, mentioned in (
            ("missing", {k: v for k, v in GOOD.items() if k != "loopres.k_loop"}, "loopres.k_loop"),
            ("shape", {**GOOD, "loopres.k_loop": ("BF16", (25, 2560))}, "loopres.k_loop"),
            ("dtype", {**GOOD, "loopres.w_pseudo": ("F32", (2, 9, 5120))}, "loopres.w_pseudo"),
            ("extra", {**GOOD, "loopres.other": ("BF16", (4,))}, "loopres.other"),
        ):
            with self.subTest(name=name):
                folder = self.adapter(tensors=tensors)
                with self.assertRaises(ModelError) as caught:
                    loopres.validate(folder)
                self.assertIn(mentioned, str(caught.exception))

    def test_weights_that_are_not_safetensors_are_refused(self):
        """The weights are read from the safetensors header at the front of
        the file: a file without one, or a header that is not JSON, is
        refused, as a folder without the manifest is no adapter at all."""
        self.weights.write_bytes(b"not a safetensors file")
        with self.assertRaises(ModelError):
            loopres.validate(self.folder)
        self.weights.write_bytes(struct.pack("<Q", 1 << 40))
        with self.assertRaises(ModelError):
            loopres.validate(self.folder)
        (self.folder / loopres.MANIFEST).unlink()
        with self.assertRaises(ModelError):
            loopres.validate(self.folder)

    def test_a_manifest_of_the_wrong_types_is_refused(self):
        """Every checked value is read whole: a manifest that names a string
        or a null where a number belongs, a number where a flag belongs, a
        float where a whole number belongs, or no num_loops at all (a PEFT
        LoRA's config, say), is refused naming the key, not a crash."""
        manifest = json.loads((SABI / loopres.MANIFEST).read_text())
        without = {key: value for key, value in manifest.items() if key != "num_loops"}
        for key, value in (
            ("num_loops", "2"),
            ("num_loops", None),
            ("num_loops", 2.0),
            ("num_loops", True),
            ("loopres_window", "2"),
            ("loopres_window", None),
            ("loopres_window", True),
            ("loopres_window", -1),
            ("max_loops", "3"),
            ("max_loops", None),
            ("lora_rank", False),
            ("per_pass_lora", 1),
            ("loopres_include_prelude", 1),
            ("loopres_granularity", 5),
            ("state_policy", 5),
        ):
            with self.subTest(key=key, value=value):
                changed = dict(manifest)
                changed[key] = value
                with self.assertRaises(ModelError) as caught:
                    loopres.validate(self.adapter(manifest=changed))
                self.assertIn(key, str(caught.exception))
        # A manifest that names no num_loops at all, a PEFT LoRA's config
        # for one, is refused naming the key.
        with self.assertRaises(ModelError) as caught:
            loopres.validate(self.adapter(manifest=without))
        self.assertIn("num_loops", str(caught.exception))
        # A window of 0 is a window this release serves.
        changed = dict(manifest)
        changed["loopres_window"] = 0
        self.assertEqual(loopres.validate(self.adapter(manifest=changed)), 2)

    def test_weights_whose_header_lies_are_refused(self):
        """The weights' header is read as tensors: a header that is not an
        object, a tensor's entry that is not one, or offsets that do not
        hold the tensor whole inside the file, are refused, not crashed on
        or accepted."""
        # A file the weights hold whole.
        whole = self.folder / "whole.safetensors"
        write_safetensors(whole, GOOD)
        good = whole.read_bytes()
        size = struct.unpack("<Q", good[:8])[0]
        tensors = json.loads(good[8 : 8 + size])
        whole.unlink()
        # A header that is not an object.
        text = b"[]"
        self.weights.write_bytes(struct.pack("<Q", len(text)) + text)
        with self.assertRaises(ModelError) as caught:
            loopres.validate(self.folder)
        self.assertIn("tensor header", str(caught.exception))
        # A tensor's entry that is not an object.
        text = json.dumps({"loopres.k_loop": 5}).encode()
        self.weights.write_bytes(struct.pack("<Q", len(text)) + text)
        with self.assertRaises(ModelError):
            loopres.validate(self.folder)
        # Offsets that lie: none at all, a range past the file, a range that
        # does not hold the tensor whole.
        for offsets in (None, [0, 1 << 40], [0, 1]):
            changed = {name: dict(info) for name, info in tensors.items()}
            changed["loopres.k_loop"]["data_offsets"] = offsets
            text = json.dumps(changed).encode()
            self.weights.write_bytes(struct.pack("<Q", len(text)) + text + b"\x00" * 8)
            with self.assertRaises(ModelError):
                loopres.validate(self.folder)
        # A file the header's last offset runs past.
        self.weights.write_bytes(good[: len(good) // 2])
        with self.assertRaises(ModelError) as caught:
            loopres.validate(self.folder)
        self.assertIn("truncated", str(caught.exception))

    def test_a_folder_without_the_manifest_names_no_passes(self):
        """A Qwen4 loop adapter's folder, or any other, is no LoopRes
        adapter: it names no passes, and --loop-adapter serves it as the kind
        its manifest names (server.server._loop_passes)."""
        self.assertIsNone(loopres.passes(QWEN4))
        self.assertIsNone(loopres.passes(QWEN4.parent))
        self.assertEqual(serve_options.LOOPRES_ADAPTER_FILES, loopres.FILES)


if __name__ == "__main__":
    unittest.main()
