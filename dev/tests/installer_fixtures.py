"""Model repositories, GGUF headers, selections and a stand-in of the Hub."""

import base64
import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
from huggingface_hub.errors import (
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.hf_api import RepoSibling
from tokenizers import pre_tokenizers

from dev.tests import fixture_files
from install import assembly, families, gguf, hub, models, upstream

DENSE = families.named("Qwen3.8-27B")
MOE = families.named("Qwen3.6-35B-A3B")
FLASH_NEXT = families.named("Qwen3.8-Flash-Next")
QWEN4 = families.named("Qwen4-35B-A3B")
FLINT = families.named("Flint")
INKLING = families.named("Inkling-2-Mini")
MUSE_GLIMMER = families.named("Muse-Glimmer-1.5-30B")
NEMOCHONK = families.named("NemoChonk-Nano-95B-A7B")
# The families of a fixture of the config the installer derives from their
# GGUF (gguf_config): their gguf-config.json, beside the release's
# config.json (Muse Glimmer's), or else their config.json, that config or the
# release's where it holds the keys of that one (Inkling 2's); an MLX
# config.json of one is mlx-config.json.
GGUF_CONFIGS = (FLASH_NEXT, QWEN4, FLINT, INKLING, MUSE_GLIMMER, NEMOCHONK)
MODEL = "mlx-community/Qwen3.8-27B-4bit"
# An MLX config.json (of a GGUF_CONFIGS family, the one the installer derives
# from its GGUF, beside its MLX mlx-config.json, or the release's, beside the
# derived gguf-config.json), a DFlash2 draft config and,
# of Qwen3.6-35B-A3B and the GGUF_CONFIGS families, a GGUF header's
# architecture metadata built like the
# family's (gguf-metadata.json) and a real GGUF's tensor table
# (gguf-tensors.json), in the family's lower-case name. The native
# configuration test reads the configs too.
CONFIGS = Path(__file__).resolve().parent / "fixtures" / "model-configs"
# The commit the main branch of every family's draft repository names.
DRAFT_COMMIT = "d" * 40
# Qwen4-35B-A3B's draft before 1.8.0, which 1.7.8 installed.
RADIXARK_DRAFT = "RadixArk/Qwen4-35B-A3B-Dflash2"
# The image preprocessing Splash implements (server/images.py).
PROCESSOR = {
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5] * 3,
    "image_std": [0.5] * 3,
}


def family_config(family, name="config.json"):
    """The family's fixture of that name."""
    return json.loads((CONFIGS / family.name.lower() / name).read_text())


def safetensors_tensors(family, name="mlx-tensors.json"):
    """The language model's tensors of a real MLX checkpoint of family's,
    name: (dtype, shape), as the fixture mlx-tensors.json keeps them: each
    tensor of every layer of one name, dtype and shape once, the layer
    number N, with the layers as [first, end, step] runs. Their headers alone
    were read: Qwen3.8-27B's mlx-community/Qwen3.8-27B-4bit (revision
    b935172e4bb5), Qwen3.6-35B-A3B's mlx-community/Qwen3.6-35B-A3B-4bit
    (38740b847e4c), Qwen3.5-122B-A10B's ornith-ai/Ornith-1.5-122B-MLX-4bit
    (06a57aba4fba), Qwen3.8-Flash-Next's mlx-community/Qwen3.8-Flash-Next-4bit
    (07b5dc6c5460), Qwen4-35B-A3B's mlx-community/Qwen4-35B-A3B-4bit
    (8f55c0174eea), Flint's mlx-community/flint-mixed-3-4bit (b1c305855ae7),
    NemoChonk-Nano-95B-A7B's
    mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp (61c1d01de54b),
    and the releases whose config.json the family's fixture is:
    Inkling-2-Mini's, thinkingmachines/Inkling-2-Mini (fcd43a4241eb), and
    Muse-Glimmer-1.5-30B's, meta-models/Muse-Glimmer-1.5-30B (4bc2b4050e6e).
    release-tensors.json keeps every tensor of
    mistralai/NemoChonk-Nano-95B-A7B-Preview (9cd610c3), an expert's number E with
    runs of its own after the layers'."""
    tensors = {}

    def numbers(runs):
        return [n for run in runs for n in range(*run)] or [None]

    for name, dtype, shape, *runs in family_config(family, name):
        layers, experts = [*runs, [], []][:2]
        for layer in numbers(layers):
            numbered = name.replace("layers.N.", f"layers.{layer}.")
            for expert in numbers(experts):
                tensors[numbered.replace(".E.", f".{expert}.")] = (dtype, shape)
    return tensors


def mlx_config(family):
    """family's MLX config.json: its mlx-config.json where it keeps one."""
    mlx = CONFIGS / family.name.lower() / "mlx-config.json"
    return family_config(family, mlx.name if mlx.exists() else "config.json")


def gguf_config(family):
    """The config the installer derives from the family's GGUF."""
    derived = CONFIGS / family.name.lower() / "gguf-config.json"
    return derived if derived.exists() else derived.with_name("config.json")


def qwen_tower(family, prefix, quantized=None):
    """The Qwen tower's tensors; `quantized` is the suffix of its scales."""
    vision = mlx_config(family)["vision_config"]
    hidden, side = vision["hidden_size"], vision["patch_size"]
    merged = hidden * vision["spatial_merge_size"] ** 2
    tensors = {}

    def linear(name, rows, columns):
        affine = quantized == ".scales"
        packed = quantized and not (affine and columns % 64)
        tensors[prefix + name + ".weight"] = (
            ("U32", [rows, columns // 8]) if packed else ("BF16", [rows, columns])
        )
        if packed:
            tensors[prefix + name + quantized] = ("BF16", [rows, columns // 64])
        if packed and affine:
            tensors[prefix + name + ".biases"] = ("BF16", [rows, columns // 64])
        tensors[prefix + name + ".bias"] = ("BF16", [rows])

    def norm(name):
        for part in (".weight", ".bias"):
            tensors[prefix + name + part] = ("BF16", [hidden])

    patch = [hidden, vision["temporal_patch_size"], side, side, 3]
    tensors[prefix + "patch_embed.proj.weight"] = ("BF16", patch)
    tensors[prefix + "patch_embed.proj.bias"] = ("BF16", [hidden])
    tensors[prefix + "pos_embed.weight"] = (
        "BF16",
        [vision["num_position_embeddings"], hidden],
    )
    for block in range(vision["depth"]):
        stem = f"blocks.{block}."
        norm(stem + "norm1")
        linear(stem + "attn.qkv", 3 * hidden, hidden)
        linear(stem + "attn.proj", hidden, hidden)
        norm(stem + "norm2")
        linear(stem + "mlp.linear_fc1", vision["intermediate_size"], hidden)
        linear(stem + "mlp.linear_fc2", hidden, vision["intermediate_size"])
    norm("merger.norm")
    linear("merger.linear_fc1", merged, merged)
    linear("merger.linear_fc2", vision["out_hidden_size"], merged)
    return tensors


def mlx_target(root, family, *, changes=None):
    """family's MLX target, with `changes` to its text model's config."""
    root.mkdir(parents=True, exist_ok=True)
    target = mlx_config(family)
    (target["text_config"] if "text_config" in target else target).update(changes or {})
    (root / "config.json").write_text(json.dumps(target))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (root / name).write_text("{}")
    fixture_files.write_safetensors_header(
        root / "model.safetensors", safetensors_tensors(family)
    )
    return root


def mlx_shards(root, family, shards, rest, tower=None):
    """family's MLX target split into `shards`, the other tensors in `rest`."""
    (root / "model.safetensors").unlink()
    language = safetensors_tensors(family)
    tensors = (tower or {}) | language
    placed = dict.fromkeys(language, rest) | shards
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": placed})
    )
    for shard in set(placed.values()):
        (root / shard).parent.mkdir(parents=True, exist_ok=True)
        fixture_files.write_safetensors_header(
            root / shard,
            {n: tensors.get(n, ("BF16", [1])) for n, s in placed.items() if s == shard},
        )


def tekken(words=()):
    """A tekken.json of Mistral's special tokens that a chat takes and a vocabulary of
    the bytes, then words, each a string of bytes."""
    names = {
        **{0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]"},
        **{5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]"},
        **{8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>"},
        **{12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]"},
        **{18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 34: "[THINK]", 35: "[/THINK]"},
        **{36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"},
    }
    vocabulary = [bytes([byte]) for byte in range(256)] + list(words)
    return {
        "config": {
            "pattern": gguf.TEKKEN_NUM3_PATTERN,
            "num_vocab_tokens": len(vocabulary),
            "default_vocab_size": 1000 + len(vocabulary),
            "default_num_special_tokens": 1000,
            "version": "v15",
        },
        "vocab": [
            {
                "rank": rank,
                "token_bytes": base64.b64encode(token).decode(),
                "token_str": None,
            }
            for rank, token in enumerate(vocabulary)
        ],
        "special_tokens": [
            {
                "rank": rank,
                "token_str": names.get(rank, f"<SPECIAL_{rank}>"),
                "is_control": rank not in (34, 35),
            }
            for rank in range(1000)
        ],
    }


# Mistral 5 Nano's shards in its own format: the last holds the head beside the
# multi-token prediction's tensors, the third the tower beside text.
RELEASE_SHARDS = [f"consolidated-0000{n}-of-00004.safetensors" for n in range(1, 5)]


def mistral_release(root, *, tensors=None, params=None):
    """Mistral 5 Nano as Mistral releases it, in headers alone; tensors changes some, None
    for one left out, and params its params.json."""
    root.mkdir(parents=True, exist_ok=True)
    stated = family_config(NEMOCHONK, "release-params.json") | (params or {})
    (root / "params.json").write_text(json.dumps(stated))
    (root / "tekken.json").write_text(json.dumps(tekken()))
    held = safetensors_tensors(NEMOCHONK, "release-tensors.json") | (tensors or {})
    held = {name: tensor for name, tensor in held.items() if tensor}

    def shard(name):
        if name.startswith("mtp") or name in ("output.weight", "norm.weight"):
            return RELEASE_SHARDS[3]
        if not name.startswith("layers."):
            return RELEASE_SHARDS[2]
        return RELEASE_SHARDS[int(name.split(".")[1]) // 36]

    placed = {name: shard(name) for name in held}
    (root / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": placed})
    )
    for file in RELEASE_SHARDS:
        fixture_files.write_safetensors_header(
            root / file, {n: t for n, t in held.items() if placed[n] == file}
        )
    return root


# A tokenizer release the tests give a family (families.TokenizerRelease).
ADDED_TOKENS = {"9": {"content": "<|im_end|>", "special": True}}
TIKTOKEN_FILES = {
    "tiktoken.model": b"tiktoken",
    "tokenizer_config.json": json.dumps(
        {
            "added_tokens_decoder": ADDED_TOKENS,
            "auto_map": {"AutoTokenizer": ["x", None]},
        }
    ).encode(),
    "encoding_release.py": b"# renders a chat",
}
RELEASE = families.TokenizerRelease(
    "someone/release",
    "c" * 40,
    tuple((name, hashlib.sha256(b).hexdigest()) for name, b in TIKTOKEN_FILES.items()),
)
RELEASE_TEMPLATE = "{{ messages }}"


def tiktoken_target(root, family, files=None):
    """family's MLX target with a tiktoken tokenizer alone; `files` change it."""
    mlx_target(root, family)
    (root / "tokenizer.json").unlink()
    (root / "tokenizer_config.json").unlink()
    for name, content in (TIKTOKEN_FILES | (files or {})).items():
        if content is not None:
            (root / name).write_bytes(content)
    return root


def tokenizer_release(root):
    """RELEASE's repository, with a whole tokenizer in tokenizer-compat/."""
    compat = root / "tokenizer-compat"
    compat.mkdir(parents=True)
    for name, content in TIKTOKEN_FILES.items():
        (root / name).write_bytes(content)
    (compat / "tokenizer.json").write_text('{"model": {}}')
    config = {"added_tokens_decoder": ADDED_TOKENS}
    (compat / "tokenizer_config.json").write_text(json.dumps(config))
    (compat / "chat_template.jinja").write_text(RELEASE_TEMPLATE)
    return root


def borrowing(test, family=DENSE, release=RELEASE):
    """Give family the tokenizer release release for the test's duration."""
    patch = mock.patch.object(
        families,
        "FAMILIES",
        tuple(
            dataclasses.replace(f, tokenizer_release=release)
            if f.name == family.name
            else f
            for f in families.FAMILIES
        ),
    )
    patch.start()
    test.addCleanup(patch.stop)


def draft_dir(root, family, **changes):
    """A release of family's draft, with `changes` to its config by dotted keys."""
    root.mkdir(parents=True, exist_ok=True)
    draft = family_config(family, "draft/config.json")
    for key, value in changes.items():
        *objects, name = key.split(".")
        node = draft
        for part in objects:
            node = node[part]
        node[name] = value
    (root / "config.json").write_text(json.dumps(draft))
    (root / "model.safetensors").write_bytes(b"draft")
    return root


# llama_token_type, stated apart from the reader under test.
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
# GGML tensor types (ggml_type).
GGML = {
    "F32": 0,
    "F16": 1,
    "Q4_1": 3,
    "Q5_0": 6,
    "Q5_1": 7,
    "Q8_0": 8,
    "Q8_1": 9,
    "Q2_K": 10,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "IQ2_XXS": 16,
    "IQ2_XS": 17,
    "IQ3_XXS": 18,
    "IQ1_S": 19,
    "IQ4_NL": 20,
    "IQ3_S": 21,
    "IQ2_S": 22,
    "IQ4_XS": 23,
    "IQ1_M": 29,
    "BF16": 30,
    "TQ2_0": 35,
    "MXFP4": 39,
    "NVFP4": 40,
    "Q2_0": 42,
    "PQ2_0": 142,
}


def write_gguf(path, values, tensors=()):
    """A GGUF header of `values` and `tensors`' (name, GGML type), without data."""
    table = [(name, [256], kind, b"") for name, kind in tensors]
    return fixture_files.write_gguf(path, values, table)


def tensor_table(family=MOE, tensors="gguf-tensors.json"):
    """The tensors of a real GGUF of family (of the fixture `tensors`), in its
    order: name, extents (innermost first) and GGML type. Qwen3.6-35B-A3B's
    are unsloth/Qwen3.6-35B-A3B-GGUF's Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
    (revision a483e9e6cbd595906af30beda3187c2663a1118c), Qwen3.8-Flash-Next's
    the three parts of unsloth/Qwen3.8-Flash-Next-GGUF's UD-IQ3_XXS (revision
    766911a6b7369840a91dbcd95f9f997acaab6cd6), Qwen4-35B-A3B's the two parts of
    unsloth/Qwen4-35B-A3B-GGUF's UD-Q4_K_M (revision
    a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3), its MTP layer in the first and
    its n-gram table in the second, whose headers alone were read, and
    NemoChonk-Nano-95B-A7B's ISTA-DASLab's IQ3_XXS (revision
    e91443894077fb5c48c426c242fe05e277bf9137)."""
    return [
        (name, extents, GGML[kind])
        for name, (kind, extents) in family_config(family, tensors).items()
    ]


def write_target(path, values, tensors):
    """A GGUF header of `values` and of tensors as tensor_table lists them."""
    table = [(name, extents, kind, b"") for name, extents, kind in tensors]
    return fixture_files.write_gguf(path, values, table)


def fixture(*, native=False, family=MOE, metadata="gguf-metadata.json"):
    """A GGUF's metadata of family's; `native` with Qwen's whole vocabulary."""
    tokens = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokens += ["ab", "<|endoftext|>", "<|im_end|>", "<think>", "<|im_start|>"]
    types = [NORMAL] * 257 + [CONTROL, CONTROL, USER_DEFINED, CONTROL]
    if native:
        padding = 248320 - len(tokens)
        tokens += [f"[unused{i}]" for i in range(padding)]
        types += [UNUSED] * padding
    return family_config(family, metadata) | {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.eos_token_id": 258,
        "tokenizer.ggml.bos_token_id": 257,
        "tokenizer.ggml.padding_token_id": 257,
        "tokenizer.chat_template": "{% for message in messages %}{{ message.content }}<|im_end|>{% endfor %}",
    }


def vision_fixture():
    return {
        "general.architecture": "clip",
        "clip.projector_type": "qwen3vl_merger",
        "clip.use_gelu": True,
        "clip.vision.block_count": 27,
        "clip.vision.embedding_length": 1152,
        "clip.vision.attention.head_count": 16,
        "clip.vision.feed_forward_length": 4304,
        "clip.vision.projection_dim": 2048,
        "clip.vision.patch_size": 16,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.image_size": 768,
        "clip.vision.is_deepstack_layers": [False] * 27,
        "clip.vision.image_mean": [0.5] * 3,
        "clip.vision.image_std": [0.5] * 3,
    }


# A build's first part at the root; its last, the n-gram table all share, in ngram/.
ISTA = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_FIRST = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
ISTA_TABLES = {t: f"ngram/Qwen4-35B-A3B-ngram-{t}.gguf" for t in ("BF16", "Q8_0")}


def ista_qwen4(root):
    """ISTA at root: the IQ3_XXS build's first part and the table at each type."""
    tensors = tensor_table(QWEN4)
    [table] = [t for t in tensors if t[0] == "per_layer_token_embd.weight"]
    split = {"split.count": 2, "split.tensors.count": len(tensors)}
    (root / "ngram").mkdir(parents=True)
    first = fixture(family=QWEN4) | split | {"split.no": 0}
    write_target(root / ISTA_FIRST, first, [t for t in tensors if t != table])
    for kind, name in ISTA_TABLES.items():
        last = [(table[0], table[1], GGML[kind])]
        write_target(root / name, split | {"split.no": 1}, last)


def linked_table(link):
    """The file an installation links as its ISTA build's last part."""
    record = assembly.verify(link)
    last = ISTA_FIRST.replace("00001-of", "00002-of")
    return "ngram/" + Path(record["files"]["target/" + last]["path"]).name


def prepared_towers(test):
    """Accept every tower: the fixtures' are a few tensors' headers."""
    test.enterContext(mock.patch.object(upstream, "check_vision"))


def small_vocabularies(test):
    """Have the engine check the fixtures' small vocabulary as the whole one."""
    check = upstream._model_check

    def checked(target_format, vision_format, config, headers, draft):
        if target_format == "gguf":
            values = json.loads(Path(config).read_text())
            text = values.get("text_config", values)
            if text["vocab_size"] < 300:
                text["vocab_size"] = 248320
                folder = Path(test.enterContext(tempfile.TemporaryDirectory()))
                config = folder / "config.json"
                config.write_text(json.dumps(values))
        return check(target_format, vision_format, config, headers, draft)

    test.enterContext(mock.patch.object(upstream, "_model_check", checked))


def selection(root, model=MODEL, **options):
    """model's selection under root/models, text only unless options say."""
    return models.Selection.of(
        root / "models",
        model,
        revision=options.get("revision"),
        language_only=options.get("language_only", True),
        draft_model=options.get("draft_model"),
        draft_revision=options.get("draft_revision"),
    )


def link_by_path(link):
    """Link a selection by its assembly's path, as releases up to 1.9.1 did."""
    built = link.resolve()
    link.unlink()
    link.symlink_to(built)


def http_error(status, kind=HfHubHTTPError, missing="Revision"):
    """A Hub refusal of `status`, as huggingface_hub raises it."""
    request = httpx.Request("GET", "https://huggingface.co/api/models/owner/model")
    return kind(
        f"{status} Client Error.\n\n{missing} Not Found for url: {request.url}.",
        response=httpx.Response(status, request=request),
    )


def missing_repository():
    """The Hub's answer to a signed-in request for a repository it does not have."""
    return http_error(404, RepositoryNotFoundError, "Repository")


def missing_revision():
    """The Hub's answer for a revision a repository lacks."""
    return http_error(404, RevisionNotFoundError)


def listing(directory):
    return sorted(
        p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()
    )


class FakeHub:
    """The Hub as huggingface_hub presents it; its downloads fill the cache."""

    def __init__(self, test, cache):
        self.cache = cache
        self.remote = cache.parent / "remote"
        self.branches = {}
        # What the next Hub request raises: resolution, or downloads.
        self.failure = self.download_failure = None
        self.requests, self.downloads, self.range_reads = [], [], []
        for name, replacement in (
            ("huggingface_hub.constants.HF_HUB_CACHE", str(cache)),
            ("huggingface_hub.constants.HF_HUB_OFFLINE", False),
            ("huggingface_hub.get_token", lambda: None),
            ("huggingface_hub.HfApi", lambda **options: self),
            ("huggingface_hub.snapshot_download", self.snapshot_download),
            ("huggingface_hub.hf_hub_download", self.hf_hub_download),
            ("huggingface_hub.HfFileSystem", lambda: self),
            ("huggingface_hub.try_to_load_from_cache", self.try_to_load_from_cache),
            ("install.hub.PIN_OWNERS", pin_owners(cache)),
        ):
            patch = mock.patch(name, replacement)
            patch.start()
            test.addCleanup(patch.stop)

    def publish(self, repo_id, commit, build, branch="main"):
        build(self.remote / repo_id / commit)
        self.branches[repo_id, branch] = commit

    def snapshot(self, repo_id, commit, cache=None):
        root = (cache or self.cache) / hub.folder_name(repo_id)
        return root / "snapshots" / commit

    def model_info(self, repo_id, *, revision=None, files_metadata, timeout):
        self.requests.append((repo_id, revision))
        assert files_metadata and timeout == hub.HUB_TIMEOUT
        if self.failure:
            raise self.failure
        commit = revision
        if not models.is_hex_digest(revision, 40):
            commit = self.branches.get((repo_id, revision or "main"))
        if not (self.remote / repo_id).is_dir():
            raise missing_repository()
        root = self.remote / repo_id / str(commit)
        if not root.is_dir():
            raise missing_revision()
        return SimpleNamespace(
            sha=commit,
            siblings=[
                RepoSibling(
                    rfilename=name,
                    size=(root / name).stat().st_size,
                    blob_id=blob_id(root / name),
                )
                for name in listing(root)
            ],
        )

    def fetch(self, repo_id, name, revision, cache=None):
        if self.download_failure:
            raise self.download_failure
        root = (cache or self.cache) / hub.folder_name(repo_id)
        path = root / "snapshots" / revision / name
        # As huggingface_hub does, a cached file is returned as it is.
        if not path.exists():
            source = self.remote / repo_id / revision / name
            blobs = root / "blobs"
            blob = blobs / blob_id(source)
            if not blob.exists():
                blobs.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, blob)
            link_blob(path, blob)
            self.downloads.append(f"{repo_id}/{name}")
        return path

    def snapshot_download(
        self,
        repo_id,
        *,
        revision,
        cache_dir,
        allow_patterns,
        max_workers,
        tqdm_class=None,
    ):
        cache = Path(cache_dir) if cache_dir is not None else None
        trees = (cache or self.cache) / hub.folder_name(repo_id) / "trees"
        trees.mkdir(parents=True, exist_ok=True)
        (trees / f"{revision}.json").write_text("{}")
        for name in allow_patterns:
            self.fetch(repo_id, name, revision, cache)
        return str(self.snapshot(repo_id, revision, cache))

    def hf_hub_download(self, repo_id, filename, *, revision):
        return str(self.fetch(repo_id, filename, revision))

    def try_to_load_from_cache(self, repo_id, filename, *, revision):
        path = self.snapshot(repo_id, revision) / filename
        return str(path) if path.is_file() else None

    def open(self, path, mode, *, revision, block_size):
        owner, name, filename = path.split("/", 2)
        self.range_reads.append(path)
        return (self.remote / owner / name / revision / filename).open(mode)


def fake_hub(test, cache, *, target=DENSE, commit="a" * 40):
    """A FakeHub of MODEL at `commit` and each family's draft at DRAFT_COMMIT."""
    fake = FakeHub(test, cache)
    fake.publish(MODEL, commit, lambda p: mlx_target(p, target))
    for family in families.FAMILIES:
        fake.publish(family.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, family))
    return fake


def blob_id(path):
    """The Git blob SHA-1 the Hub names the file at `path` by."""
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def link_blob(entry, blob):
    """Link `entry`, a snapshot's file, to `blob` as huggingface_hub does."""
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.unlink(missing_ok=True)
    entry.symlink_to(os.path.relpath(blob, entry.parent))


def cached_snapshot(cache, repo_id, commit, build):
    """repo_id at `commit` as a download leaves it in the Hub cache."""
    snapshot = cache / hub.folder_name(repo_id) / "snapshots" / commit
    built = build(snapshot)
    blobs = snapshot.parent.parent / "blobs"
    blobs.mkdir(exist_ok=True)
    for entry in [p for p in snapshot.rglob("*") if p.is_file() and not p.is_symlink()]:
        blob = blobs / blob_id(entry)
        if not blob.exists():
            shutil.copyfile(entry, blob)
        link_blob(entry, blob)
    return built


def blob_bytes(cache, repo_id=None):
    """The bytes of the blobs in the Hub cache, of repo_id's or every repository's."""
    folders = [cache / hub.folder_name(repo_id)] if repo_id else cache.glob("models--*")
    return sum(
        blob.stat().st_size
        for folder in folders
        for blob in (folder / "blobs").glob("*")
    )


def pins(cache):
    return sorted(ref.name for ref in cache.glob("*/refs/splash/*/*"))


def pin_owners(cache):
    """Where the test keeps the records of whose each pin is (hub.PIN_OWNERS)."""
    return cache.parent / "pin-owners"
