import contextlib
import dataclasses
import functools
import hashlib
import io
import json
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from dev.tests.install import test_video
from dev.tests.install.test_fasth3 import SMALL, TD, small, small_linears
from dev.tests.install.test_video import ENCODER_SHARDS, header, qk_norm, tensors, tree
from dev.tests.installer_fixtures import FakeHub, selection
from install import (
    assembly,
    conversion,
    families,
    fasth3,
    h3,
    hub,
    image,
    image_recipe,
    local,
    models,
    upstream,
    video,
)
from install.families import H3, H3_IMAGE

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "dev/tests/fixtures/model-configs/minimax-h3-image"
RELEASE, ENCODER = H3_IMAGE.release, H3_IMAGE.encoder
COMMITS = {RELEASE: "1" * 40, ENCODER: "2" * 40}
VARIANT = H3_IMAGE.variants["int8-6"]
DIT = f"dit-{VARIANT.dit}"
ONE = ("F32", np.zeros(1, np.float32))
LICENSE = "MiniMax-H3-Image Community License Agreement\n"
TOKENIZER = {
    f"tokenizer/{n}": "{}"
    for n in ("merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
}
# The small image VAE decoder the units run on (image_recipe's constants).
SMALL_VAE = {"VAE_D": 128, "VAE_H": 2, "VAE_HD": 64, "VAE_F": 256, "VAE_LAYERS": 2}
SMALL_OUT = 3 * 4 * 4
# The release's files the conversion reads besides the transformer's shards,
# and the 7 timesteps of the adaLN tables, written out rather than taken from
# the code under test.
INPUTS = (
    "transformer/model.safetensors.index.json",
    "transformer/config.json",
    "pdd_fused_heads.safetensors",
    "pdd_config.json",
    "scheduler/scheduler_config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "vae/config.json",
)
TABLE = [0.0, 0.03247630596160889, 0.11245149374008179, 0.25, 0.4672260880470276,
         0.7679911255836487, float(np.float32(0.999))]  # fmt: skip


def fixture(name):
    return json.loads((FIXTURES / name).read_text())


def configs(small_dims):
    """The release's configs, the fixtures' (5f904730's), with the small
    DiT's and decoder's dimensions when small_dims."""
    transformer, vae = fixture("transformer-config.json"), fixture("vae-config.json")
    if small_dims:
        transformer |= {"hidden_size": SMALL["D"], "num_attention_heads": SMALL["H"],
                        "ffn_hidden_size": SMALL["F"]}  # fmt: skip
        vae["vit_decoder_kwargs"] |= {
            "heads": SMALL_VAE["VAE_H"],
            "num_layers": SMALL_VAE["VAE_LAYERS"],
        }
    return {
        image.CONFIG: json.dumps(transformer),
        image.VAE_CONFIG: json.dumps(vae),
        image.PDD_CONFIG: json.dumps(fixture("pdd_config.json")),
        image.SCHEDULER: json.dumps(fixture("scheduler-config.json")),
    }


def release_files(transformer, index, pdd, vae, small_dims):
    """MiniMax's release: the transformer's shards (index: name -> shard),
    the heads, the VAE, the configs, the tokenizer and LICENSE."""
    shards = {}
    for name, shard in index.items():
        shards.setdefault(shard, {})[name] = transformer[name]
    files = {image.TRANSFORMER + s: h3.safetensors(t) for s, t in shards.items()}
    files[image.INDEX] = json.dumps({"weight_map": index})
    files[image.HEADS] = h3.safetensors(pdd, {"format": "pt"})
    files[image.VAE] = h3.safetensors(vae, {"format": "pt"})
    files |= configs(small_dims) | TOKENIZER
    files |= {
        "LICENSE": LICENSE,
        "README.md": "",
        "transformer_diffusers/config.json": "{}",
    }
    return files


def small_release():
    """The release of a small DiT (test_fasth3.SMALL) and VAE decoder
    (SMALL_VAE), FL2VA's native names: bf16, but the time embedder, patch
    projection, output head and RoPE buffer fp32."""
    D, PATCH = SMALL["D"], 96
    ada = {"adaln_proj.linear.weight": (36, TD), "adaln_proj.linear.bias": (36,)}
    s = {
        f"blocks.{i}.{n}": v
        for i in range(h3.BLOCKS)
        for n, v in (small_linears(True) | ada).items()
    }
    s |= {
        f"token_refiner.blocks.{b}.{n}": v
        for b in range(2)
        for n, v in small_linears(True).items()
    }
    s |= {"time_embedder.proj_in.weight": (TD, 256), "time_embedder.proj_in.bias": (TD,),
          "time_embedder.proj_out.weight": (TD, TD), "time_embedder.proj_out.bias": (TD,),
          "condition_proj.weight": (D, 16), "condition_proj.bias": (D,),
          "final_layer.adaln_proj.linear.weight": (2 * D, TD), "final_layer.adaln_proj.linear.bias": (2 * D,),
          "token_refiner.final_norm.weight": (D,), "final_layer.norm.weight": (D,),
          "video_patch_proj.weight": (D, PATCH), "video_patch_proj.bias": (D,),
          "final_layer.video_out.weight": (PATCH, D), "final_layer.video_out.bias": (PATCH,),
          "rope.inv_freq": (16,)}  # fmt: skip
    transformer = small(
        1, s, ("time_embedder.", "video_patch", "final_layer.video_out", "rope.")
    )
    # The image variant's QKFIX blocks get the gains above h3.QKFIX_GAIN that
    # small gives the video's (fasth3.QKFIX), whose others get gain 1.
    for b in set(fasth3.QKFIX) ^ set(VARIANT.qkfix):
        for p in "qk":
            x = qk_norm(b, p) if b in VARIANT.qkfix else np.ones(h3.HD, np.float32)
            transformer[f"blocks.{b}.attn.{p}_norm.weight"] = ("BF16", h3.bf16_bits(x))
    names = sorted(transformer)
    index = {
        n: f"model-0000{1 + k * 3 // len(names)}-of-00003.safetensors"
        for k, n in enumerate(names)
    }
    rng = np.random.default_rng(7)

    def f32(*shape):
        return ("F32", rng.standard_normal(shape).astype(np.float32))

    pdd = {"video_out.weight": f32(6, 96, D), "video_out.bias": f32(6, 96)}
    VD, VF = SMALL_VAE["VAE_D"], SMALL_VAE["VAE_F"]
    vae = {"decoder.x_embedder.weight": f32(VD, 24), "decoder.x_embedder.bias": f32(VD),
           "post_quant_conv.weight": f32(24, 24, 1, 1), "post_quant_conv.bias": f32(24),
           "decoder.register_tokens": f32(1, 4, VD), "decoder.mask_token": f32(1, 1, VD),
           "decoder.norm_out.weight": f32(VD), "decoder.norm_out.bias": f32(VD),
           "decoder.proj_out.weight": f32(SMALL_OUT, VD), "decoder.proj_out.bias": f32(SMALL_OUT),
           "encoder.conv_in.weight": f32(4), "quant_conv.weight": f32(4)}  # fmt: skip
    for i in range(SMALL_VAE["VAE_LAYERS"]):
        p = f"decoder.transformer_blocks.{i}."
        vae |= {p + "attn.to_qkv.weight": f32(3 * VD, VD), p + "attn.to_qkv.bias": f32(3 * VD),
                p + "attn.to_out.weight": f32(VD, VD), p + "attn.to_out.bias": f32(VD),
                p + "ff.w1.weight": f32(2 * VF, VD), p + "ff.w1.bias": f32(2 * VF),
                p + "ff.w2.weight": f32(VD, VF), p + "ff.w2.bias": f32(VD),
                **{p + n: f32(VD) for n in ("norm1.weight", "norm2.weight", "scale1", "scale2")}}  # fmt: skip
    return release_files(transformer, index, pdd, vae, True)


class SmallDims:
    """A test on the small DiT and VAE decoder: image_recipe, fasth3.py and
    h3.py take their dimensions."""

    def small_dims(self):
        for module, dims in ((h3, SMALL), (fasth3, SMALL), (image_recipe, SMALL_VAE)):
            self.enterContext(mock.patch.multiple(module, **dims))

    def written(self, stage):
        """path -> SHA-256 of each file stage holds."""
        return {
            p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }


# pdd_config.json of MiniMaxAI/MiniMax-H3-Image at 5f904730.
PDD_SIGMAS = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
]


class ImageFamilyTests(unittest.TestCase):
    def test_the_image_family_is_not_a_language_model_family(self):
        self.assertNotIn(H3_IMAGE, families.FAMILIES)
        self.assertIsNone(families.named(H3_IMAGE.name))
        self.assertEqual(H3_IMAGE.target_format, "h3-image")
        self.assertNotEqual(H3_IMAGE.target_format, H3.target_format)

    def test_every_source_is_pinned_by_commit(self):
        self.assertEqual(
            H3_IMAGE.revisions[H3_IMAGE.release],
            "5f90473023975e6271b0ed1dd84c4e88e4bbc6d3",
        )
        for repo, revision in H3_IMAGE.revisions.items():
            self.assertRegex(revision, r"^[0-9a-f]{40}$", repo)
        self.assertEqual(set(H3_IMAGE.revisions), {H3_IMAGE.release, H3.encoder})
        # The license it prints links the license at the pinned commit.
        self.assertIn(
            f"/MiniMaxAI/MiniMax-H3-Image/blob/{H3_IMAGE.revisions[H3_IMAGE.release]}"
            "/LICENSE",
            H3_IMAGE.license,
        )
        self.assertEqual(H3_IMAGE.license_files, ("LICENSE",))
        self.assertTrue(H3_IMAGE.notice.startswith("MiniMax-H3-Image is licensed"))

    def test_the_sigmas_are_the_releases_and_survive_the_timestep_round_trip(self):
        self.assertEqual(list(H3_IMAGE.sigmas), PDD_SIGMAS)
        sigmas = np.array(H3_IMAGE.sigmas, np.float32)
        self.assertTrue(np.array_equal(sigmas.astype(np.float64), PDD_SIGMAS))
        timesteps = np.float32(1) - sigmas
        self.assertTrue(np.array_equal(np.float32(1) - timesteps, sigmas))
        self.assertTrue(np.all(np.diff(sigmas) < 0))
        self.assertTrue(0 < H3_IMAGE.reference_timestep < 1)


# The release's tensors no unit reads: the transformer's RoPE buffer (the
# engine computes RoPE), the decoder's mask token (diffusers never reads it),
# and the VAE's encoder (editing).
NOT_READ = ("rope.inv_freq", "decoder.mask_token", "encoder.", "quant_conv.")


class TensorMapTest(unittest.TestCase):
    def test_every_tensor_of_the_release_is_read_or_named_not_read(self):
        # The release's tensor names at 5f904730, each read by a unit or on
        # NOT_READ, never both.
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        fake = FakeHub(self, root / "hub")
        names = fixture("tensors.json")
        files = release_files(dict.fromkeys(names["transformer"], ONE), names["transformer"],
                              dict.fromkeys(names["heads"], ONE), dict.fromkeys(names["vae"], ONE), False)  # fmt: skip
        fake.publish(RELEASE, COMMITS[RELEASE], functools.partial(tree, files=files))
        release = hub.Repository.resolve(RELEASE, COMMITS[RELEASE])
        # Through install.image.units, which the installer calls.
        units = image.units(root / "stage", "int8-6", VARIANT, release)
        readers = {}
        for unit in units:
            for source, read in unit.reads() if unit.reads else ():
                for name in read:
                    readers.setdefault((source.name, name), []).append(unit.name)
        everything = [
            (image.TRANSFORMER + s, n) for n, s in names["transformer"].items()
        ]
        everything += [(image.HEADS, n) for n in names["heads"]]
        everything += [(image.VAE, n) for n in names["vae"]]
        self.assertEqual(
            (len(names["transformer"]), len(names["heads"]), len(names["vae"])),
            (531, 2, 416),
        )
        self.assertEqual(set(readers) - set(everything), set())
        shared = {}
        for file, name in everything:
            skipped = name.startswith(NOT_READ)
            self.assertNotEqual(skipped, (file, name) in readers, name)
            if len(readers.get((file, name), ())) > 1:
                shared[name] = sorted(readers[(file, name)])
        # Read twice, by design: the QK norms (their block, and the manifest,
        # which takes the gains of all 100), the time embedder (prep and the
        # tables' embedding) and the final adaLN (prep and its table).
        norms = {f"blocks.{i}.attn.{p}_norm.weight": sorted([f"block {i}", "manifest"])
                 for i in range(h3.BLOCKS) for p in "qk"}  # fmt: skip
        both = {
            n: ["prep inputs", "time embedding"]
            for n in names["transformer"]
            if n.startswith("time_embedder.")
        }
        both |= {n: ["adaLN tables", "prep inputs"] for n in names["transformer"]
                 if n.startswith("final_layer.adaln_proj.")}  # fmt: skip
        self.assertEqual(shared, norms | both)
        # Each block reads its 10 tensors; the decoder 296 + post_quant_conv's 2.
        self.assertEqual(
            {
                len([k for k, v in readers.items() if f"block {i}" in v])
                for i in range(h3.BLOCKS)
            },
            {10},
        )
        decoder = [k for k, v in readers.items() if k[0] == image.VAE]
        self.assertEqual(len(decoder), 295 + 2)
        self.assertNotIn((image.VAE, "decoder.mask_token"), readers)


class ImageConversionTest(SmallDims, unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.small_dims()
        self.fake = FakeHub(self, self.root / "hub")
        self.files = small_release()
        self.fake.publish(
            RELEASE, COMMITS[RELEASE], functools.partial(tree, files=self.files)
        )
        self.release = hub.Repository.resolve(RELEASE, COMMITS[RELEASE])

    def convert(self, name, variant=VARIANT):
        stage = self.root / name
        units = image_recipe.units(stage, "int8-6", variant, self.release)
        with contextlib.redirect_stdout(io.StringIO()):
            conversion.convert(stage, units, name)
        return stage

    def test_converting_twice_gives_the_same_bytes(self):
        first, second = self.convert("first"), self.convert("second")
        written = self.written(first)
        self.assertEqual(written, self.written(second))
        want = {f"{DIT}/fasth3-w8-block{i:02d}.safetensors" for i in range(h3.BLOCKS)}
        want |= {f"{DIT}/qkfix-block{i:02d}.safetensors" for i in VARIANT.qkfix}
        want |= {f"{DIT}/{n}" for n in ("prep.safetensors", "io.safetensors", H3_IMAGE.heads,
                                        H3_IMAGE.adaln, H3_IMAGE.dit_manifest)}  # fmt: skip
        want |= {f"vae/{n}" for n in image.VAE_FILES} | {image.NOTICE, conversion.FILES}
        # No scratch is left.
        self.assertEqual(set(written), want)
        self.assertEqual(
            json.loads((first / conversion.FILES).read_text()).keys(),
            want - {conversion.FILES},
        )

    def test_the_entry_is_what_the_engine_reads(self):
        stage = self.convert("entry")
        dit = stage / DIT
        # The heads, byte for byte, under their names.
        source = tensors(self.fake.remote / RELEASE / COMMITS[RELEASE] / image.HEADS)
        written = tensors(dit / H3_IMAGE.heads)
        self.assertEqual(
            written,
            {
                "heads.weight": source["video_out.weight"],
                "heads.bias": source["video_out.bias"],
            },
        )
        # The audio stream's tensors, zero, of the shapes DitWeights::loadIo reads.
        io_tensors = tensors(dit / "io.safetensors")
        D = SMALL["D"]
        for name, shape in (("audio_patch_proj.weight", [D, 32]), ("audio_patch_proj.bias", [D]),
                            ("final_layer.audio_out.weight", [32, D]), ("final_layer.audio_out.bias", [32])):  # fmt: skip
            dtype, found, data = io_tensors[name]
            self.assertEqual(
                (dtype, found, data),
                ("F32", shape, bytes(4 * int(np.prod(shape)))),
                name,
            )
        self.assertEqual(header(dit / "io.safetensors")["__metadata__"],
                         {"format": "h3-io-v1", "audio": "zero: no audio stream"})  # fmt: skip
        # The keys the pinned loader checks (DitWeights.mm requireFormat,
        # qkfixBlocksOf), as the runtime's headers name them.
        manifest = json.loads((dit / H3_IMAGE.dit_manifest).read_text())
        quant = dict(re.findall(r"^#define (QUANT_VIDEO_W8\w*) (\S+)$",
                                (REPO / "runtime/metal/abi/QuantFormat.h").read_text(), re.M))  # fmt: skip
        fasth3_format = re.search(r'kFastH3Format\[\] = "([^"]+)"',
                                  (REPO / "runtime/video/model/FastH3.hpp").read_text()).group(1)  # fmt: skip
        self.assertEqual(manifest["format"], fasth3_format)
        self.assertEqual(
            f"{manifest['hadamard']['group']}u", quant["QUANT_VIDEO_W8_GROUP"]
        )
        self.assertEqual(
            f"{manifest['hadamard']['seed']:#x}u", quant["QUANT_VIDEO_W8_SEED"]
        )
        self.assertEqual(
            sorted(manifest["qkfix"]["blocks"], key=int),
            [str(b) for b in VARIANT.qkfix],
        )
        for block, entry in manifest["qkfix"]["blocks"].items():
            self.assertTrue((dit / entry["file"]).is_file(), block)
            self.assertIn(f"blocks.{block}.qkfix.wqkv", tensors(dit / entry["file"]))
        # No video schedule, so the video engine's contract refuses the DiT.
        self.assertNotIn("schedule", manifest)
        self.assertEqual(manifest["image"] | {"recipe": None}, {
            "recipe": None, "source": f"{RELEASE}@{COMMITS[RELEASE]} transformer", "steps": 6,
            "sigmas": list(H3_IMAGE.sigmas), "sampler": "euler-velocity",
            "heads": {"file": "heads.safetensors", "weight": "heads.weight", "bias": "heads.bias"},
            "adaln": {"file": "adaln.safetensors", "timesteps": manifest["image"]["adaln"]["timesteps"],
                      "reference_timestep": manifest["image"]["adaln"]["timesteps"][-1]},
            "vae": "vae/manifest_image_dec.json", "audio": "none"})  # fmt: skip
        self.assertEqual(manifest["image"]["recipe"], "h3-image-w8a8-v1+r1+video-r2")
        # The tables: the 7 timesteps of 2.3, every block's and the final layer's.
        table = TABLE
        self.assertEqual(manifest["image"]["adaln"]["timesteps"], table)
        adaln = tensors(dit / H3_IMAGE.adaln)
        self.assertEqual(
            np.frombuffer(adaln["adaln.image.table"][2], "<f4").tolist(), table
        )
        self.assertEqual(adaln["adaln.image.final"][:2], ("BF16", [7, 2 * D]))
        self.assertEqual(
            tensors(dit / "fasth3-w8-block07.safetensors")["blocks.7.adaln.table"][:2],
            ("BF16", [7, 36]),
        )
        self.assertEqual(header(dit / "fasth3-w8-block07.safetensors")["__metadata__"],
                         {"format": "h3-w8a8-fasth3-v1", "block": "7"})  # fmt: skip
        # The decoder's manifest, and its latent space the engine's.
        vae = json.loads((stage / "vae/manifest_image_dec.json").read_text())
        self.assertEqual((vae["format"], len(vae["layers"]), vae["dims"]["out"], vae["dims"]["patch"],
                          vae["dims"]["registers"], vae["tile"]), ("h3-image-vae-dec-w8-v1", 2, SMALL_OUT, 4, 4,
                                                                   {"size": 256, "min_overlap": 64}))  # fmt: skip
        self.assertEqual(vae["bytes"], (stage / "vae/image_vae_dec.bin").stat().st_size)
        latents = (REPO / "runtime/video/model/Latents.hpp").read_text()
        for name, values in (
            ("Mean", image_recipe.LATENTS_MEAN),
            ("Std", image_recipe.LATENTS_STD),
        ):
            found = re.search(
                r"kVaeLatent%s\[24\] = \{([^}]*)\}" % name, latents
            ).group(1)
            self.assertEqual(tuple(float(x) for x in found.split(",")), values)
        self.assertEqual((stage / image.NOTICE).read_text(), H3_IMAGE.notice + "\n")

    def test_the_qkfix_blocks_are_the_gain_rules(self):
        # Above the gain threshold, else the top block.
        self.assertEqual(image_recipe.qkfix_blocks([1.0, 20.0, 3.5, 19.9]), (1,))
        # A gain of exactly 20 is not above it, though another block's is.
        self.assertEqual(image_recipe.qkfix_blocks([20.0, 25.0]), (1,))
        self.assertEqual(image_recipe.qkfix_blocks([25.0, 20.0, 21.0]), (0, 2))
        self.assertEqual(
            image_recipe.qkfix_blocks([20.5, 1.0, 144.0, 1249.0]), (0, 2, 3)
        )
        self.assertEqual(image_recipe.qkfix_blocks([4.0] * 50), (0,))
        # A variant whose blocks the gains do not give is refused, before
        # any block is converted.
        units = image_recipe.units(self.root / "other", "int8-6", dataclasses.replace(VARIANT, qkfix=(45, 48)),
                                   self.release)  # fmt: skip
        self.assertEqual(units[0].name, "manifest")
        with self.assertRaisesRegex(
            models.ModelError,
            re.escape(f"give the QKFIX blocks {list(VARIANT.qkfix)}, not [45, 48]"),
        ):
            units[0].run(conversion.fetch(units[0].reads(), ThreadPoolExecutor(1)))
        with self.assertRaisesRegex(models.ModelError, "qkfix names blocks"):
            image_recipe.units(
                self.root / "none",
                "int8-6",
                dataclasses.replace(VARIANT, qkfix=()),
                self.release,
            )

    def test_a_release_of_another_schedule_or_decoder_is_refused(self):
        for commit, name, change, error in (
            ("5", image.PDD_CONFIG, {"sigmas": [1.0, 0.5, 0.0]}, "is not the 6 steps"),
            ("6", image.SCHEDULER, {"euler_update_form": "x0"}, "velocity Euler"),
            ("7", image.CONFIG, {"num_layers": 48}, "num_layers is 48"),
            ("8", image.VAE_CONFIG, {"latents_std": [1.0] * 24}, "2D ViT decoder"),
        ):
            files = self.files | {
                name: json.dumps(json.loads(self.files[name]) | change)
            }
            self.fake.publish(
                RELEASE, commit * 40, functools.partial(tree, files=files)
            )
            with self.assertRaisesRegex(models.ModelError, error):
                image_recipe.units(
                    self.root,
                    "int8-6",
                    VARIANT,
                    hub.Repository.resolve(RELEASE, commit * 40),
                )


class KeyTest(unittest.TestCase):
    def test_the_key_changes_with_any_input_and_no_other_file(self):
        self.assertEqual(sorted(image.INPUTS), sorted(INPUTS))
        names = [*INPUTS, "transformer/model-00001-of-00002.safetensors",
                 "transformer/model-00002-of-00002.safetensors"]  # fmt: skip
        others = ["README.md", "LICENSE", "tokenizer/vocab.json", "text_encoder/model.safetensors",
                  "transformer_diffusers/diffusion_pytorch_model-00001-of-00012.safetensors"]  # fmt: skip

        def release(changed=None):
            sizes = {n: (1, hashlib.sha256((n + ("x" if n == changed else "")).encode()).hexdigest())
                     for n in names + others}  # fmt: skip
            return SimpleNamespace(name=RELEASE, files=frozenset(sizes), sizes=sizes)

        key = image.entry_key(release(), VARIANT)
        self.assertEqual(
            len({key, *(image.entry_key(release(n), VARIANT) for n in names)}),
            1 + len(names),
        )
        self.assertEqual({image.entry_key(release(n), VARIANT) for n in others}, {key})
        # The QKFIX blocks are in the key: their measured list re-keys the entry.
        self.assertNotEqual(
            image.entry_key(release(), dataclasses.replace(VARIANT, qkfix=(3,))), key
        )
        # A numerics change of the video recipes the units call re-keys it too.
        with mock.patch.object(video, "REVISION", video.REVISION + 1):
            self.assertNotEqual(image.entry_key(release(), VARIANT), key)
        # So does the notice the conversion writes into the entry.
        other = dataclasses.replace(H3_IMAGE, notice=H3_IMAGE.notice + " ")
        with mock.patch.object(image, "H3_IMAGE", other):
            self.assertNotEqual(image.entry_key(release(), VARIANT), key)
        self.assertEqual(image.recipe_identity(), "h3-image-w8a8-v1+r1+video-r2")
        with self.assertRaisesRegex(
            models.ModelError, "missing files MiniMax-H3-Image needs: pdd_config.json"
        ):
            listed = release()
            del listed.sizes[image.PDD_CONFIG]
            image.inputs(listed)


class ImageInstallTest(SmallDims, unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cache, self.models = self.root / "hub", self.root / "models"
        self.small_dims()
        for patch in (
            mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(self.cache)),
            mock.patch.dict(H3_IMAGE.revisions, COMMITS),
            mock.patch.dict(H3.revisions, test_video.COMMITS),
        ):
            self.enterContext(patch)
        self.fake = FakeHub(self, self.cache)
        self.fake.publish(
            RELEASE, COMMITS[RELEASE], functools.partial(tree, files=small_release())
        )
        encoder = {
            "config.json": "{}",
            **ENCODER_SHARDS,
            "model.safetensors.index.json": "{}",
        }
        self.fake.publish(
            ENCODER, COMMITS[ENCODER], functools.partial(tree, files=encoder)
        )
        self.converted = []
        convert = conversion.convert
        self.enterContext(mock.patch.object(
            conversion, "convert", lambda stage, units, label: (
                "text encoder" in label or self.converted.append(label), convert(stage, units, label))))  # fmt: skip

    def install(self, model=f"{RELEASE}:int8-6"):
        chosen = selection(self.root, model, language_only=False)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            outcome = upstream.prepare(chosen)
        return outcome, chosen.link, output.getvalue()

    def test_an_image_release_installs_through_upstream_prepare(self):
        # The image release routes to image.prepare.
        outcome, link, output = self.install()
        self.assertEqual(outcome, upstream.UPDATED)
        self.assertIn(H3_IMAGE.license, output)
        record = assembly.verify(link, full=True)
        listed = hub.Repository.resolve(RELEASE, COMMITS[RELEASE])
        key = image.entry_key(listed, VARIANT)
        self.assertEqual(
            (record["family"], record["target_format"]), (H3_IMAGE.name, "h3-image")
        )
        self.assertEqual(record["sources"], {"target": {"repo": RELEASE, "revision": COMMITS[RELEASE]},
                                             "encoder": {"repo": ENCODER, "revision": COMMITS[ENCODER]}})  # fmt: skip
        self.assertEqual(record["image"] | {"encoder": None},
                         {"variants": ["int8-6"], "key": key, "sources": {}, "encoder": None})  # fmt: skip
        entry = self.models / assembly.CONVERTED / key
        paths = {name: Path(e["path"]) for name, e in record["files"].items()}
        self.assertEqual(paths["NOTICE"], entry / "NOTICE")
        self.assertEqual(
            paths[f"weights/{DIT}/{H3_IMAGE.heads}"], entry / DIT / H3_IMAGE.heads
        )
        self.assertEqual(
            paths["weights/vae/image_vae_dec.bin"], entry / "vae/image_vae_dec.bin"
        )
        release = self.fake.snapshot(RELEASE, COMMITS[RELEASE])
        self.assertEqual(
            {n for n in paths if n.startswith("tokenizer/")}, set(TOKENIZER)
        )
        self.assertEqual(paths["LICENSE"], release / "LICENSE")
        self.assertIn(f"encoder/{video.ENCODER_INDEX}", paths)
        self.assertEqual(image.installed(link), {"int8-6": VARIANT})
        # The weights are read by ranges, never downloaded.
        self.assertEqual([d for d in self.fake.downloads if d.endswith(".safetensors")
                          and not d.startswith(ENCODER)], [])  # fmt: skip
        self.assertIn(f"{RELEASE}/{image.HEADS}", self.fake.range_reads)
        # A start converts nothing.
        self.assertEqual(self.install()[0], upstream.UP_TO_DATE)
        self.assertEqual(self.converted, [f"{RELEASE}:int8-6"])
        with self.assertRaisesRegex(models.ModelError, "has no variant int8-8"):
            self.install(f"{RELEASE}:int8-8")

    def test_an_image_model_takes_no_language_model_option_or_spec(self):
        options = "it takes no DFlash2 draft, vision projector or language-only"
        for option, spec, refusal in (
            ({"draft_model": "owner/draft"}, None, options),
            ({"draft_revision": "main"}, None, options),
            ({"language_only": True}, None, options),
            ({}, {"checkpoint": "x"}, "is an image model: it takes no spec"),
        ):  # fmt: skip
            with self.subTest(option=option, spec=spec):
                chosen = selection(
                    self.root, f"{RELEASE}:int8-6", **{"language_only": False} | option
                )
                with self.assertRaisesRegex(models.ModelError, refusal):
                    upstream.prepare(dataclasses.replace(chosen, spec=spec))

    def test_a_branch_that_is_no_longer_the_release_is_refused(self):
        # The branch's listing is asked for at each start (a commit's is not).
        chosen = selection(
            self.root, f"{RELEASE}:int8-6", language_only=False, revision="main"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            upstream.prepare(chosen)
        index = self.fake.remote / RELEASE / COMMITS[RELEASE] / H3_IMAGE.release_index
        index.unlink()
        with self.assertRaisesRegex(models.ModelError, "is not MiniMax's release"):
            upstream.prepare(chosen)

    def test_each_family_goes_to_its_own_installer(self):
        # A video release still goes to video.prepare, an image one to
        # image.prepare; and an image record, without the Hub.
        for repo, commit, files in (
            (
                H3.release,
                test_video.COMMITS[H3.release],
                test_video.SOURCES[H3.release],
            ),
        ):
            self.fake.publish(repo, commit, functools.partial(tree, files=files))
        calls = []
        with (
            mock.patch.object(
                video, "prepare", lambda s, t, i: calls.append(("video", s.repo_id))
            ),
            mock.patch.object(
                image, "prepare", lambda s, t, i: calls.append(("image", s.repo_id))
            ),
        ):
            for model in (H3.release, RELEASE):
                upstream.prepare(selection(self.root, model, language_only=False))
        self.assertEqual(calls, [("video", H3.release), ("image", RELEASE)])
        self.assertFalse(video.is_source(hub.Repository.resolve(RELEASE).files))
        self.assertFalse(image.is_source(hub.Repository.resolve(H3.release).files))
        # Images converted before: image.prepare_local, through local.py.
        _, link, _ = self.install()
        target = self.root / "converted"
        tree(
            target,
            {"tokenizer/tokenizer.json": "{}", "LICENSE": LICENSE, "NOTICE": "n"},
        )
        for name in (
            f"{DIT}/{n}"
            for n in (
                "manifest.json",
                "adaln.safetensors",
                "heads.safetensors",
                "a.bin",
            )
        ):
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_text("")
        (target / "vae").mkdir()
        for name in image.VAE_FILES:
            (target / "vae" / name).write_text("")
        self.assertTrue(image.is_local(target) and not video.is_local(target))
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = local.prepare_local_model(target, models_dir=self.models)
        record = assembly.verify(prepared, full=True)
        self.assertEqual(
            (record["target_format"], record["image"]["variants"]),
            ("h3-image", ["int8-6"]),
        )
        self.assertEqual(Path(record["files"]["NOTICE"]["path"]), target / "NOTICE")
        self.assertEqual(
            Path(record["files"][f"weights/{DIT}/a.bin"]["path"]),
            target / DIT / "a.bin",
        )
        (target / DIT / "heads.safetensors").unlink()
        with self.assertRaisesRegex(
            models.ModelError, "missing files MiniMax-H3-Image needs"
        ):
            local.prepare_local_model(target, models_dir=self.models)
        release = tree(self.root / "release", {image.INDEX: "{}", image.HEADS: ""})
        with self.assertRaisesRegex(models.ModelError, "converts as it installs"):
            local.prepare_local_model(release, models_dir=self.models)

    def test_the_text_encoder_package_is_the_video_installations(self):
        # One package, of one key, for a video and an image installation.
        def units(stage, variant, release, vdn, run_engine):
            names = [
                f"dit-{variant}/{n}"
                for n in ("vdn-w8-block00.safetensors", H3.adaln, H3.dit_manifest)
            ]
            names += ["vae/v.bin", "audio/a.bin", "preview/p.bin"]
            return [
                conversion.Unit(
                    "all", tuple(names), lambda t: dict.fromkeys(names, b"")
                )
            ]

        for repo, files in test_video.SOURCES.items():
            if repo != H3.encoder:
                self.fake.publish(
                    repo, test_video.COMMITS[repo], functools.partial(tree, files=files)
                )
        _, image_link, _ = self.install()
        with mock.patch.object(h3, "units", units):
            _, video_link, _ = self.install(f"{H3.release}:vdn-8")
        image_record, video_record = (
            assembly.verify(link) for link in (image_link, video_link)
        )
        self.assertEqual(
            image_record["image"]["encoder"], video_record["video"]["encoder"]
        )
        package = image_record["image"]["encoder"]["key"]
        self.assertEqual(
            package,
            video.encoder_package(
                hub.Repository.resolve(ENCODER, COMMITS[ENCODER])
            ).key,
        )
        self.assertEqual(len(list((self.models / assembly.CONVERTED).iterdir())), 3)
        for record in (image_record, video_record):
            self.assertEqual({e["path"] for n, e in record["files"].items() if n == f"encoder/{video.ENCODER_INDEX}"},
                             {str(self.models / assembly.CONVERTED / package / video.ENCODER_INDEX)})  # fmt: skip
        # Without the Hub, each reads the package its installation records.
        packages = image.recorded_packages(self.models)
        self.assertEqual(
            packages, {(ENCODER, COMMITS[ENCODER]): image_record["image"]["encoder"]}
        )

    def test_an_installation_restarts_offline_and_refuses_a_moved_pin(self):
        _, link, _ = self.install()
        served = link.resolve()
        self.fake.failure = OSError("unreachable")
        outcome, _, _ = self.install()
        self.assertEqual((outcome, link.resolve()), (upstream.UNREACHABLE, served))
        self.assertEqual(len(self.converted), 1)
        # The pin moved: the installed commit no longer stands in for it,
        # and without the Hub nothing can be installed.
        H3_IMAGE.revisions[RELEASE] = "9" * 40
        with self.assertRaises(models.ModelError):
            self.install()
        self.assertEqual(link.resolve(), served)
        # With the Hub and the pin's commit published, it installs anew.
        self.fake.failure = None
        files = small_release() | {"README.md": "moved"}
        self.fake.publish(RELEASE, "9" * 40, functools.partial(tree, files=files))
        self.assertEqual(self.install()[0], upstream.UPDATED)
        self.assertEqual(
            assembly.verify(link)["sources"]["target"]["revision"], "9" * 40
        )
        self.assertEqual(len(self.converted), 1)


if __name__ == "__main__":
    unittest.main()
