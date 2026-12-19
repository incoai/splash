"""Muse Glimmer 1.5's GGUFs (general.architecture muse-glimmer, context
1'048'576): the configuration and tokenizer the installer derives from a
header like unsloth/Muse-Glimmer-1.5-30B-GGUF's Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf,
with its vision tower's from unsloth's muse-glimmer-1.5 projector, and its
installation of one with Meta's official DFlash2 draft, which states no
finish of its own and takes its target's. Its scalar metadata, its tensor
table, the configuration derived from it, the vision configuration of its
release and its chat template are fixtures
(dev/tests/fixtures/model-configs/muse glimmer 1.5), as is its draft's."""

import contextlib
import io
import json
import re
import struct
import tempfile
import unittest
from pathlib import Path

from tokenizers import pre_tokenizers
from transformers import AutoTokenizer

from dev.tests.installer_fixtures import (
    CONFIGS,
    CONTROL,
    GGML,
    NORMAL,
    FakeHub,
    draft_dir,
    glimmer_15_vision_fixture,
    glimmer_projector_tensors,
    prepared_towers,
    selection,
    tensor_table,
    vision_fixture,
    write_target,
)
from dev.tests.server_fixtures import NATIVE_CONTEXT
from install import assembly, families, gguf, local, models, upstream
from server import constraints
from server.chat_format import GLIMMER15
from server.chat_templates import ChatTemplates
from server.tokenization import PromptTokenizer

FAMILY = families.named("Muse Glimmer 1.5")
FIXTURES = CONFIGS / "muse glimmer 1.5"
TEMPLATE = (CONFIGS.parent / "chat_templates/muse_glimmer_1_5.jinja").read_text()
LAYERS = 52
BASE = 200000
# Its 2048 control tokens from ID 200000: those its template and stops
# name, and reserved ones.
NAMED = {
    200000: "<|begin_of_text|>",
    200001: "<|end_of_text|>",
    200007: "<|eom|>",
    200008: "<|eot|>",
    200018: "<|finetune_right_pad|>",
    200022: "<|start|>",
    200023: "<|message|>",
}
ADDED = [
    NAMED.get(index, f"<|reserved_special_token_{index - BASE}|>")
    for index in range(BASE, BASE + 2048)
]
# Pieces of the reasoning's opening " to=self<|message|>" at their real IDs
# (GLIMMER15.think_start_ids, 1.0's), and the merges that make them.
PIECES = {328: "Ġto", 19669: "=self"}
STEPS = ["Ġt", "=s", "=se", "=sel"]
MERGES = ["Ġ t", "Ġt o", "= s", "=s e", "=se l", "=sel f"]
# The layer types its sliding_window_pattern's flags state: three sliding,
# then one full, of its 52 layers.
FLAGS = [layer % 4 != 3 for layer in range(LAYERS)]


def header_values():
    """The header's metadata: the fixture's architecture metadata and a
    tokenizer of Muse Glimmer's 202048 tokens, its control tokens and the
    pieces of its reasoning's opening at their IDs."""
    tokens = sorted(pre_tokenizers.ByteLevel.alphabet()) + STEPS
    while len(tokens) < BASE:
        tokens.append(PIECES.get(len(tokens), f"[base{len(tokens)}]"))
    return json.loads((FIXTURES / "gguf-metadata.json").read_text()) | {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "llama4",
        "tokenizer.ggml.tokens": tokens + ADDED,
        "tokenizer.ggml.token_type": [NORMAL] * BASE + [CONTROL] * len(ADDED),
        "tokenizer.ggml.merges": MERGES,
        "tokenizer.ggml.bos_token_id": 200000,
        "tokenizer.ggml.eos_token_id": 200001,
        "tokenizer.ggml.eot_token_id": 200008,
        "tokenizer.ggml.padding_token_id": 200018,
        "tokenizer.ggml.add_bos_token": True,
        "tokenizer.ggml.add_sep_token": False,
        "tokenizer.chat_template": TEMPLATE,
    }


class Glimmer15GgufTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        prepared_towers(self)

    def metadata(self, values=None):
        path = write_target(
            self.root / "glimmer.gguf",
            header_values() if values is None else values,
            (),
        )
        return gguf.Metadata(path)

    def projector(self, values=None, tensors=None):
        path = write_target(
            self.root / "mmproj-BF16.gguf",
            glimmer_15_vision_fixture() if values is None else values,
            glimmer_projector_tensors() if tensors is None else tensors,
        )
        return gguf.Metadata(path, tensors=True)

    def test_the_projector_s_config_is_the_release_s(self):
        # unsloth's muse-glimmer-1.5 projector describes the tower Muse
        # Glimmer 1.5's release states, and the processor Splash prepares
        # images for (14-pixel patches merged 2x2).
        config = gguf.model_config(self.metadata(), self.projector())
        expected = json.loads((FIXTURES / "vision-config.json").read_text())
        # The header's epsilon is a float32, the release's 1e-5.
        epsilon = config["vision_config"].pop("layer_norm_eps")
        self.assertEqual(epsilon, struct.unpack("<f", struct.pack("<f", 1e-5))[0])
        del expected["vision_config"]["layer_norm_eps"]
        self.assertEqual({key: config[key] for key in expected}, expected)
        self.assertEqual(
            config["text_config"],
            json.loads((FIXTURES / "config.json").read_text())["text_config"],
        )
        self.assertEqual(
            gguf.processor_config(self.projector()),
            {
                "patch_size": 14,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.5] * 3,
                "image_std": [0.5] * 3,
            },
        )

    def test_a_projector_of_another_tower_is_refused(self):
        tensors = glimmer_projector_tensors()
        for values, table, reason in (
            (
                glimmer_15_vision_fixture()
                | {"clip.vision.projector_type": "qwen3vl_merger"},
                tensors,
                "missing or invalid GGUF metadata: clip.use_gelu",
            ),
            (
                glimmer_15_vision_fixture() | {"clip.vision.spatial_merge_size": 0},
                tensors,
                "spatial_merge_size",
            ),
            (
                {
                    key: value
                    for key, value in glimmer_15_vision_fixture().items()
                    if key != "clip.vision.attention.layer_norm_epsilon"
                },
                tensors,
                "layer_norm_epsilon",
            ),
            (glimmer_15_vision_fixture(), tensors[:1], "position table"),
            (
                glimmer_15_vision_fixture(),
                [*tensors[:2], ("mm.0.weight", [4096, 4096], tensors[2][2])],
                "vision adapter",
            ),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(models.ModelError, reason),
            ):
                gguf.model_config(self.metadata(), self.projector(values, table))

    def test_the_derived_config_is_the_fixture(self):
        config = gguf.model_config(self.metadata())
        self.assertEqual(config, json.loads((FIXTURES / "config.json").read_text()))
        text = config["text_config"]
        self.assertEqual(text["max_position_embeddings"], 1048576)
        self.assertEqual(
            text["layer_types"],
            ["sliding_attention" if slides else "full_attention" for slides in FLAGS],
        )
        self.assertEqual(text["eos_token_id"], [200001, 200008])

    def test_the_sliding_pattern_is_a_flag_array_or_a_period(self):
        # unsloth's 1.5 GGUFs state a flag a layer; their 1.0's a period.
        for value, expected in (
            (
                FLAGS,
                [
                    "sliding_attention" if slides else "full_attention"
                    for slides in FLAGS
                ],
            ),
            (
                4,
                [
                    "sliding_attention" if layer % 4 < 3 else "full_attention"
                    for layer in range(LAYERS)
                ],
            ),
        ):
            with self.subTest(value=value if isinstance(value, int) else "flags"):
                values = header_values()
                values["muse-glimmer.attention.sliding_window_pattern"] = value
                config = gguf.model_config(self.metadata(values))
                self.assertEqual(config["text_config"]["layer_types"], expected)

    def test_the_tokens_ending_a_turn_are_stated_or_its_eos_and_eot(self):
        stated = header_values() | {"tokenizer.ggml.eog_token_ids": [200001]}
        config = gguf.model_config(self.metadata(stated))
        self.assertEqual(config["text_config"]["eos_token_id"], [200001])

    def test_metadata_the_config_cannot_state_is_refused(self):
        for name, value in (
            ("attention.sliding_window_pattern", 0),
            ("attention.sliding_window_pattern", True),
            ("attention.sliding_window_pattern", [True] * (LAYERS - 1)),
            ("attention.sliding_window_pattern", None),
            ("attention.sliding_window", None),
            ("logit_scale", None),
            ("final_logit_softcapping", None),
            ("attention.layer_norm_rms_epsilon", None),
        ):
            with self.subTest(name=name, value=value):
                values = header_values()
                key = f"muse-glimmer.{name}"
                if value is None:
                    del values[key]
                else:
                    values[key] = value
                with self.assertRaisesRegex(models.ModelError, re.escape(key)):
                    gguf.model_config(self.metadata(values))
        values = header_values()
        del values["tokenizer.ggml.eot_token_id"]
        with self.assertRaisesRegex(models.ModelError, "eot_token_id"):
            gguf.model_config(self.metadata(values))

    def test_the_derived_tokenizer_is_glimmer_s_and_its_format_s(self):
        files = gguf.tokenizer_files(self.metadata())
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        tokenizer = AutoTokenizer.from_pretrained(
            self.root / "tokenizer", local_files_only=True
        )
        # llama4's splits: the reasoning's opening reads as its real tokens.
        self.assertEqual(
            tokenizer.encode(GLIMMER15.think_open, add_special_tokens=False),
            list(GLIMMER15.think_start_ids),
        )
        self.assertEqual(
            tokenizer.decode([200022, 200023, 200007], skip_special_tokens=True), ""
        )
        self.assertEqual(
            (tokenizer.bos_token, tokenizer.eos_token),
            ("<|begin_of_text|>", "<|end_of_text|>"),
        )
        # The server reads it in Muse Glimmer 1.5's chat format, reuses its
        # prompts' tokens after <|eot|> and serves its template unchanged,
        # whose generation prompt leaves the reasoning to the model.
        constraints.validate_tokenizer(tokenizer, GLIMMER15)
        self.assertTrue(
            PromptTokenizer(
                tokenizer, GLIMMER15.message_boundary, NATIVE_CONTEXT
            ).enabled
        )
        self.assertEqual(files["tokenizer/chat_template.jinja"].decode(), TEMPLATE)
        template = ChatTemplates(tokenizer).select(None)
        self.assertEqual(
            {text for text, _ in template.generation_prompts.values()},
            {"<|start|>assistant"},
        )

    def glimmer_gguf(self, path, values=None):
        """A GGUF target of the header (values) and tensor table at path,
        and its vision projector beside it, as unsloth names its BF16 one."""
        path.parent.mkdir(parents=True, exist_ok=True)
        write_target(
            path, header_values() if values is None else values, tensor_table(FAMILY)
        )
        write_target(
            path.parent / "mmproj-BF16.gguf",
            glimmer_15_vision_fixture(),
            glimmer_projector_tensors(),
        )
        return path

    def test_a_repository_installs_its_vision_tower_unless_language_only(self):
        # The engine checks the derived config, the projector's tower, the
        # tensor table and the draft against the family's.
        repo, variant = "unsloth/Muse-Glimmer-1.5-30B-GGUF", "UD-Q4_K_XL"
        target = f"Muse-Glimmer-1.5-30B-{variant}.gguf"
        draft = draft_dir(self.root / "draft", FAMILY)
        for language_only, vision, downloads in (
            (False, "enabled", [target, "mmproj-BF16.gguf"]),
            (True, "disabled", [target]),
        ):
            with self.subTest(language_only=language_only):
                fake = FakeHub(self, self.root / vision / "hub")
                fake.publish(
                    repo, "a" * 40, lambda root: self.glimmer_gguf(root / target)
                )
                chosen = selection(
                    self.root / vision,
                    f"{repo}:{variant}",
                    language_only=language_only,
                    draft_model=str(draft),
                )
                with (
                    contextlib.redirect_stdout(io.StringIO()) as output,
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    upstream.prepare(chosen)
                self.assertIn(
                    f"as Muse Glimmer 1.5 (gguf); draft {draft}; vision {vision}.",
                    output.getvalue(),
                )
                record = assembly.verify(chosen.link, full=True)
                self.assertEqual(
                    (record["family"], record["vision_format"]),
                    ("Muse Glimmer 1.5", "gguf" if vision == "enabled" else "none"),
                )
                self.assertEqual((chosen.link / "vision").exists(), vision == "enabled")
                self.assertEqual(
                    sorted(fake.downloads),
                    sorted(f"{repo}/{name}" for name in downloads),
                )

    def test_a_draft_that_states_no_finish_is_taken_from_its_target(self):
        # Meta's Muse-Glimmer-1.5-30B-assistant states no output_multiplier
        # or final_logit_softcapping of its own: DFlashDraft runs its
        # target's finish either way, so the installation takes it.
        root = self.root.resolve()
        target = self.glimmer_gguf(root / "model" / "glimmer.gguf")
        draft = draft_dir(root / "draft", FAMILY)
        with contextlib.redirect_stdout(io.StringIO()):
            link = local.prepare_local_model(target, draft, models_dir=root / "models")
        self.assertEqual(assembly.verify(link)["family"], "Muse Glimmer 1.5")

    def test_a_draft_of_another_scale_or_cap_is_refused(self):
        root = self.root.resolve()
        target = self.glimmer_gguf(root / "model" / "glimmer.gguf")
        for key, value in (
            ("dflash_config.output_multiplier", 0.2),
            ("dflash_config.final_logit_softcapping", 30.0),
        ):
            with self.subTest(key=key):
                draft = draft_dir(root / key, FAMILY, **{key: value})
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaises(models.ModelError),
                ):
                    local.prepare_local_model(target, draft, models_dir=root / "models")

    def test_local_files_serve_images_with_their_projector(self):
        root = self.root.resolve()
        target = self.glimmer_gguf(root / "model" / "glimmer.gguf")
        mmproj = target.parent / "mmproj-BF16.gguf"
        draft = draft_dir(root / "draft", FAMILY)

        def prepare(**options):
            with contextlib.redirect_stdout(io.StringIO()):
                return local.prepare_local_model(
                    target, draft, models_dir=root / "models", **options
                )

        self.assertEqual(assembly.verify(prepare())["vision_format"], "none")
        self.assertEqual(
            assembly.verify(prepare(mmproj=mmproj))["vision_format"], "gguf"
        )
        # unsloth's Q8_0 projector, whose matrices are Q8_0, loads too.
        q8 = write_target(
            root / "model" / "mmproj-Q8_0.gguf",
            glimmer_15_vision_fixture(),
            [
                *glimmer_projector_tensors()[:2],
                ("mm.0.weight", [6144, 4096], GGML["Q8_0"]),
            ],
        )
        self.assertEqual(assembly.verify(prepare(mmproj=q8))["vision_format"], "gguf")
        # And a K-quant projector of the versioned type, whose matrices are
        # Q4_K and Q6_K: upstream.read_projector reads its type under
        # clip.vision's key, as 1.5's release states it.
        kquant = write_target(
            root / "model" / "mmproj-kquant.gguf",
            glimmer_15_vision_fixture(),
            [
                *glimmer_projector_tensors()[:2],
                ("v.blk.0.attn_q.weight", [1536, 1536], GGML["Q4_K"]),
                ("v.blk.0.attn_v.weight", [1536, 1536], GGML["Q6_K"]),
                ("mm.0.weight", [6144, 4096], GGML["BF16"]),
            ],
        )
        self.assertEqual(
            assembly.verify(prepare(mmproj=kquant))["vision_format"], "gguf"
        )
        # A Qwen tower's projector is no Muse Glimmer's.
        qwen = write_target(
            root / "model" / "mmproj-qwen.gguf",
            vision_fixture(),
            [("v.patch_embd.weight", [256], GGML["F32"])],
        )
        with self.assertRaisesRegex(models.VisionError, "mmproj-qwen.gguf"):
            prepare(mmproj=qwen)


if __name__ == "__main__":
    unittest.main()
