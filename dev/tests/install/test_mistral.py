"""Mistral 5 Nano in Mistral's own format: the configuration derived from its
params.json, the tokenizer derived from a tekken.json, and its installation."""

import base64
import collections
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import regex
from tokenizers import Tokenizer

from dev.benchmarks import chat_prompts
from dev.tests.installer_fixtures import (
    CONFIGS,
    NEMOCHONK,
    RELEASE_SHARDS,
    FakeHub,
    draft_dir,
    fake_hub,
    listing,
    mistral_release,
    prepared_towers,
    selection,
    tekken,
)
from install import assembly, gguf, hub, local, mistral, models, upstream

FIXTURES = CONFIGS / "nemochonk-nano-95b-a7b"
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
SAMPLES = (
    "The quick brown fox jumps over the lazy dog. The dog doesn't mind, it's asleep.",
    "Voilà, une phrase française où l'élève a reçu ses résultats.",
    "Größere Straßen führen über die Brücke; die Brücke führt über den Fluß.",
    "Привет, как дела? Всё хорошо, спасибо.",
    "مرحبا بالعالم، كيف حالك؟",
    "नमस्ते दुनिया, आप कैसे हैं?",
    "日本語の文章と中文的句子、그리고 한국어 문장.",
    "ภาษาไทยไม่มีช่องว่าง",
    "1 12 123 1234 12345 1234567890 3.14159 1,000,000 ٣٤٥٦ ²³",
    "def f(x):\n    if x > 10:\n        return x ** 2  # a comment\n\n\n\tprint('a')\r\n",
    '{"k": [1, 2.5, null], "path": "https://example.com/a_b?c=d&e=%20"}',
    "  two   three    four\n\n\n \n\t\t tabs \u00a0\u3000 wide ",
    "👩‍👩‍👧‍👦 🏳️‍🌈 e\u0301 \u00e9 \x00\x7f\u200b\ufeff",
    "HTTPServerError camelCase SCREAMING_CASE",
    "xyz",
    "xyzzy",
)


def pieces(text):
    return [piece.encode() for piece in regex.findall(gguf.TEKKEN_NUM3_PATTERN, text)]


def trained(texts, merges):
    """The tokens that `merges` steps of byte-level BPE training add for texts."""
    words = collections.Counter(p for text in texts for p in pieces(text))
    split = {word: [bytes([byte]) for byte in word] for word in words}
    tokens = []
    for _ in range(merges):
        pairs = collections.Counter()
        for word, parts in split.items():
            for pair in zip(parts, parts[1:], strict=False):
                pairs[pair] += words[word]
        if not pairs:
            break
        token = b"".join(max(pairs, key=lambda pair: (pairs[pair], pair)))
        if token not in tokens:
            tokens.append(token)
        split = {word: merged(parts, token) for word, parts in split.items()}
    return tokens


def merged(parts, token):
    result = []
    for part in parts:
        if result and result[-1] + part == token:
            result[-1] = token
        else:
            result.append(part)
    return result


def encoded(ranks, text):
    """text's token IDs by tekken's own definition: the IDs past the special tokens of
    each piece whole, or of its bytes with the pair of the lowest rank merged first."""
    ids = []
    for piece in pieces(text):
        parts = [piece] if piece in ranks else [bytes([byte]) for byte in piece]
        while True:
            found = [
                (ranks[left + right], at)
                for at, (left, right) in enumerate(zip(parts, parts[1:], strict=False))
                if left + right in ranks
            ]
            if not found:
                break
            _, at = min(found)
            parts[at : at + 2] = [parts[at] + parts[at + 1]]
        ids += [1000 + ranks[part] for part in parts]
    return ids


class MistralFormatTests(unittest.TestCase):
    def params(self, changes=()):
        """The release's params.json with changes, by dotted keys."""
        params = json.loads((FIXTURES / "release-params.json").read_text())
        for key, value in dict(changes).items():
            *objects, name = key.split(".")
            node = params
            for part in objects:
                node = node[part]
            node[name] = value
        return params

    def refuses(self, pattern, make, *arguments):
        with self.assertRaisesRegex(models.ModelError, pattern):
            make(*arguments)

    def test_params_state_the_config_the_engine_takes(self):
        config = mistral.model_config(self.params())
        self.assertEqual(
            config, json.loads((FIXTURES / "release-config.json").read_text())
        )
        # What the config derived from a GGUF states, it states alike.
        derived = json.loads((FIXTURES / "config.json").read_text())["text_config"]
        del derived["eos_token_id"]
        self.assertEqual(derived, {n: config["text_config"][n] for n in derived})
        text = self.params()
        del text["vision_encoder"]
        self.assertNotIn("vision_config", mistral.model_config(text))

    def test_params_of_another_computation_are_refused(self):
        for key, value in (
            ("ffn_type", "swiglu"),
            ("nope", None),
            ("yarn", {"beta": 32}),
            ("ssmax_scaling", 0),
            ("gdp.output_gate", "none"),
            ("gdp.decay.activation", "exp"),
            ("moe.renorm_strategy", "SOFTMAX"),
            ("moe.shortcut_moe_pos1", False),
            ("dsa.rope_head_dim", 64),
            ("residual.wide_residual.wide_embedding", True),
        ):
            with self.subTest(key=key):
                self.refuses(
                    f"params.json states an unsupported {key}: ",
                    mistral.model_config,
                    self.params({key: value}),
                )
        for changes, refusal in (
            ({"vision_encoder.mm_projector_id": "mlp"}, "unsupported mm_projector_id"),
            ({"n_layers": 40}, "unsupported n_layers"),
            ({"dsa.sharing": "off,full"}, "unsupported dsa.sharing"),
            ({"moe.expert_latent_dim": None}, "not state moe.expert_latent_dim$"),
            ({"gdp": None}, "unsupported gdp.output_gate: None"),
            ({"hybrid_layer_pattern": None}, "describes no model Splash loads"),
        ):
            with self.subTest(changes=changes):
                self.refuses(refusal, mistral.model_config, self.params(changes))

    def tokenizer(self, stated):
        files = mistral.tokenizer_files(stated, 4096)
        self.assertEqual({"config.json", *files}, set(mistral.DERIVED_FILES))
        return (
            Tokenizer.from_str(files["tokenizer/tokenizer.json"].decode()),
            json.loads(files["tokenizer/tokenizer_config.json"]),
        )

    def test_the_tokenizer_encodes_as_tekken_defines(self):
        # "xyz" is a token no merge makes: a piece of its own, but no part of "xyzzy".
        words = [w for w in trained(SAMPLES, 500) if w not in (b"xy", b"yz", b"xyz")]
        stated = tekken([*words, b"xyz"])
        backend, config = self.tokenizer(stated)
        ranks = {
            base64.b64decode(entry["token_bytes"]): entry["rank"]
            for entry in stated["vocab"]
        }
        self.assertGreater(len(ranks), 600)
        for text in SAMPLES:
            with self.subTest(text=text):
                ids = encoded(ranks, text)
                found = backend.encode(text, add_special_tokens=False).ids
                self.assertEqual(found, ids)
                self.assertEqual(backend.encode(text).ids, [1, *ids])
                self.assertEqual(backend.decode(ids), text)
        self.assertEqual(encoded(ranks, "xyz"), [1000 + ranks[b"xyz"]])
        self.assertNotIn(1000 + ranks[b"xyz"], encoded(ranks, "xyzzy"))
        # Each entry's own bytes, and each special token's text.
        self.assertEqual(backend.get_vocab_size(), 1000 + len(ranks))
        characters = mistral._byte_characters()
        for token, rank in ranks.items():
            text = "".join(chr(characters[byte]) for byte in token)
            self.assertEqual(backend.id_to_token(1000 + rank), text)
        for entry in stated["special_tokens"]:
            name, rank = entry["token_str"], entry["rank"]
            self.assertEqual(backend.id_to_token(rank), name)
            self.assertEqual(
                backend.encode("a" + name, add_special_tokens=False).ids,
                [1000 + ranks[b"a"], rank],
            )
            added = config["added_tokens_decoder"][str(rank)]
            self.assertEqual(
                (added["content"], added["special"]), (name, entry["is_control"])
            )
        self.assertEqual(
            [config[f"{name}_token"] for name in ("bos", "eos", "pad")],
            ["<s>", "</s>", "<pad>"],
        )
        self.assertEqual(config["model_max_length"], 4096)

    def test_a_vocabulary_past_the_stated_size_is_left_out(self):
        stated = tekken([b"ab", b"abc"])
        stated["config"]["default_vocab_size"] -= 1
        backend, _ = self.tokenizer(stated)
        self.assertEqual(backend.get_vocab_size(), 1257)

    def test_a_tekken_file_of_another_form_is_refused(self):
        def changed(change):
            stated = tekken([b"ab"])
            change(stated)
            return stated

        for change, refusal in (
            (lambda t: t["config"].update(pattern=r"\w+"), "unsupported .* pattern"),
            (lambda t: t["config"].update(default_vocab_size=1000), "vocabulary size"),
            (lambda t: t["config"].update(default_vocab_size=1300), "vocabulary$"),
            (lambda t: t["vocab"][3].update(rank=4), "vocabulary$"),
            (lambda t: t["vocab"][3].update(token_bytes="*"), "vocabulary$"),
            (
                lambda t: t["vocab"][3].update(
                    token_bytes=t["vocab"][4]["token_bytes"]
                ),
                "vocabulary$",
            ),
            (lambda t: t["vocab"][256].update(token_bytes=""), "vocabulary$"),
            (lambda t: t["vocab"][3].update(token_bytes="YWI4"), "missing byte tokens"),
            (lambda t: t["special_tokens"].pop(), "special tokens"),
            (lambda t: t["special_tokens"][2].update(is_control=1), "special tokens"),
            (
                lambda t: t["special_tokens"][2].update(token_str="</a>"),
                "lacks .* </s>",
            ),
        ):
            with self.subTest(refusal=refusal):
                self.refuses(refusal, mistral.tokenizer_files, changed(change), 4096)


class MistralInstallationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.cache = self.root / "hub"

    @staticmethod
    def quietly(call, *arguments, **options):
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return call(*arguments, **options), output.getvalue()

    def published(self, **options):
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda root: mistral_release(root, **options))
        return fake

    def files(self, link):
        """The assembly's files by folder, its record checked."""
        record = assembly.verify(link, full=True)
        self.assertEqual(
            (record["family"], record["target_format"]),
            (NEMOCHONK.name, "mlx-affine"),
        )
        self.assertEqual(
            sorted(p.name for p in (link / "tokenizer").iterdir()),
            ["config.json", "tokenizer.json", "tokenizer_config.json"],
        )
        self.assertEqual(
            models.read_json(link / "config.json"),
            json.loads((FIXTURES / "release-config.json").read_text()),
        )
        self.assertEqual(
            listing(link / "target"), [*RELEASE_SHARDS, "params.json", "tekken.json"]
        )
        return record

    def test_the_hub_installs_its_shards_alone(self):
        prepared_towers(self)
        fake = self.published()
        remote = fake.remote / MODEL / ("a" * 40)
        (remote / "README.md").write_text("read me")
        chosen = selection(self.root, MODEL, language_only=False)
        self.quietly(upstream.prepare, chosen)
        record = self.files(chosen.link)
        self.assertEqual(record["vision_format"], "safetensors")
        self.assertEqual(listing(chosen.link / "vision"), [RELEASE_SHARDS[2]])
        self.assertEqual(
            sorted(n for n in fake.downloads if n.startswith(MODEL)),
            sorted(
                f"{MODEL}/{name}"
                for name in (
                    *RELEASE_SHARDS,
                    "consolidated.safetensors.index.json",
                    "params.json",
                    "tekken.json",
                )
            ),
        )
        # The snapshot holds nothing of another tool's.
        snapshot = fake.snapshot(MODEL, "a" * 40)
        entries = [Path(entry["path"]) for entry in record["files"].values()]
        self.assertFalse(hub._holds_others(snapshot, entries, set()))
        # Offline it starts as it is, and a new adapter derives its metadata again.
        fake.failure = fake.download_failure = OSError("offline")
        downloads = list(fake.downloads)
        self.quietly(upstream.prepare, chosen)
        self.assertEqual(assembly.verify(chosen.link), record)
        with mock.patch.object(mistral, "ADAPTER", "new"):
            _, output = self.quietly(upstream.prepare, chosen)
        self.assertIn("the params.json metadata adapter changed", output)
        self.assertNotEqual(self.files(chosen.link)["metadata"], record["metadata"])
        self.assertEqual(fake.downloads, downloads)

    def test_it_needs_no_prediction_tensors(self):
        fixture = json.loads((FIXTURES / "release-tensors.json").read_text())
        self.assertTrue(any(name.startswith("mtp") for name, *_ in fixture))
        left_out = {"mtp_linear.weight": None, "mtp_layers.0.gate.weight": None}
        self.published(tensors=left_out)
        chosen = selection(self.root, MODEL)
        self.quietly(upstream.prepare, chosen)
        self.assertEqual(self.files(chosen.link)["vision_format"], "none")

    def test_the_engine_refuses_shards_before_their_download(self):
        gate, expert = "layers.5.gate.weight", "layers.5.experts.511.w2.weight"
        for index, (tensors, refusal) in enumerate(
            (
                ({expert: None}, f"missing source tensor: {expert}"),
                ({expert: ("U8", [767, 2048])}, f"does not match: {expert}"),
                ({gate: ("BF16", [512, 3071])}, gate),
            )
        ):
            with self.subTest(refusal=refusal):
                self.cache = self.root / f"hub-{index}" / "cache"
                fake = self.published(tensors=tensors)
                chosen = selection(self.root / str(index), MODEL)
                with self.assertRaisesRegex(models.ModelError, refusal):
                    self.quietly(upstream.prepare, chosen)
                self.assertFalse([n for n in fake.downloads if "consolidated-" in n])

    def test_a_tower_the_engine_refuses_leaves_a_text_model(self):
        tower = "vision_encoder.transformer.layers.29.attention.wq.weight"
        self.published(tensors={tower: ("BF16", [2048, 2047])})
        chosen = selection(self.root, MODEL, language_only=False)
        _, output = self.quietly(upstream.prepare, chosen)
        self.assertIn(tower, output)
        self.assertEqual(self.files(chosen.link)["vision_format"], "none")

    def test_params_the_engine_refuses_name_what_differs(self):
        self.published(params={"hidden_dim": 8192})
        with self.assertRaisesRegex(
            models.ModelError, "text config intermediate_size mismatch"
        ):
            self.quietly(upstream.prepare, selection(self.root, MODEL))

    def test_a_folder_serves_in_place(self):
        prepared_towers(self)
        FakeHub(self, self.cache).failure = AssertionError("used the network")
        target = mistral_release(self.root / "NemoChonk-Nano-95B-A7B-Preview")
        draft = draft_dir(self.root / "draft", NEMOCHONK)
        for language_only, vision in ((False, "safetensors"), (True, "none")):
            prepared, _ = self.quietly(
                local.prepare_local_model,
                target,
                draft,
                models_dir=self.root / "models",
                language_only=language_only,
            )
            record = self.files(prepared)
            self.assertEqual(record["vision_format"], vision)
            self.assertEqual(
                {
                    Path(entry["path"]).parent
                    for name, entry in record["files"].items()
                    if name.startswith(("target/", "vision/"))
                },
                {target},
            )

    def test_shards_without_their_index_name_it(self):
        target = mistral_release(self.root / "NemoChonk-Nano-95B-A7B-Preview")
        (target / "consolidated.safetensors.index.json").unlink()
        with self.assertRaisesRegex(
            models.ModelError, "need their index, consolidated.safetensors.index.json"
        ):
            self.quietly(
                local.prepare_local_model,
                target,
                draft_dir(self.root / "draft", NEMOCHONK),
                models_dir=self.root / "models",
                language_only=True,
            )

    def test_the_benchmarks_chat_requests_take_the_familys_template(self):
        # The release holds no chat template, and thinking off is its least effort.
        prepared, _ = self.quietly(
            local.prepare_local_model,
            mistral_release(self.root / "NemoChonk-Nano-95B-A7B-Preview"),
            draft_dir(self.root / "draft", NEMOCHONK),
            models_dir=self.root / "models",
            language_only=True,
        )
        tokenizer, template = chat_prompts.model_tokenizer(prepared)
        self.assertIsNone(tokenizer.chat_template)
        header = '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]'
        text = chat_prompts.TEXTS[0]
        self.assertEqual(
            chat_prompts.render_text(tokenizer, text, template),
            f"{header}{text}[/INST]",
        )
        counting = chat_prompts.encode(tokenizer, f"{header}{text}[/INST]")
        self.assertEqual(chat_prompts.model_prompts(prepared)[0], counting)
        self.assertEqual(chat_prompts.model_profile_tokens(prepared)[3], counting)

    def test_a_config_json_beside_params_makes_an_mlx_model(self):
        self.assertTrue(mistral.released(("params.json", "tekken.json")))
        for files in (
            ("params.json", "tekken.json", "config.json"),
            ("params.json", "tokenizer.model.v3"),
        ):
            self.assertFalse(mistral.released(files))


if __name__ == "__main__":
    unittest.main()
