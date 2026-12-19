"""What the installer tests share: model and draft repositories, GGUF
headers, selections, Hub errors, and FakeHub, the stand-in for the Hugging
Face Hub that the upstream and GGUF tests install from. The installer checks
a model's configuration with the engine, build/splash, which make
test-python builds."""

import dataclasses
import hashlib
import json
import os
import shutil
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
from install import assembly, families, hub, models, upstream

DENSE = families.named("Qwen3.8-27B")
MOE = families.named("Qwen3.6-35B-A3B")
FLASH_NEXT = families.named("Qwen3.8-Flash-Next")
QWEN4 = families.named("Qwen4-35B-A3B")
FLINT = families.named("Flint")
INKLING = families.named("Inkling-2-Mini")
# The families whose config.json fixture is the one the installer derives
# from their GGUF, or the release's where it holds the keys of that one
# (Inkling 2's); an MLX config.json of one is mlx-config.json.
GGUF_CONFIGS = (FLASH_NEXT, QWEN4, FLINT, INKLING)
MODEL = "mlx-community/Qwen3.8-27B-4bit"
# An MLX config.json (of a GGUF_CONFIGS family, and of Muse Glimmer and its
# 1.5, the ones the installer derives from their GGUFs, beside their MLX
# mlx-config.json — 1.5's MLX pair is 1.0's at its window), a DFlash2 draft
# config and, of Qwen3.6-35B-A3B, Muse Glimmer and the GGUF_CONFIGS families,
# a GGUF header's architecture metadata built like the family's
# (gguf-metadata.json) and a real GGUF's tensor table (gguf-tensors.json), in
# the family's lower-case name. The native configuration test reads the
# configs too.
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
    """The family's fixture configuration at name: its MLX config.json,
    draft/config.json, its DFlash2 draft's, gguf-metadata.json or
    gguf-tensors.json."""
    return json.loads((CONFIGS / family.name.lower() / name).read_text())


def safetensors_tensors(family):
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
    Muse Glimmer's mlx-community/Muse-Glimmer-30B-4bit (3e7677d7a40d) and
    Inkling-2-Mini's release, thinkingmachines/Inkling-2-Mini (fcd43a4241eb),
    whose config.json the family's fixture is. Muse Glimmer 1.5's is 1.0's:
    1.5 changes no weight of 1.0's, and no MLX conversion of 1.5 has been
    read; re-cut it from a release's when one is."""
    tensors = {}
    for name, dtype, shape, *runs in family_config(family, "mlx-tensors.json"):
        layers = [n for run in runs[0] for n in range(*run)] if runs else [None]
        for layer in layers:
            tensors[name.replace(".layers.N.", f".layers.{layer}.")] = (dtype, shape)
    return tensors


def mlx_config(family):
    """family's MLX config.json: its mlx-config.json where it keeps one."""
    mlx = CONFIGS / family.name.lower() / "mlx-config.json"
    return family_config(family, mlx.name if mlx.exists() else "config.json")


def qwen_tower(family, prefix, quantized=None):
    """The tensors of the Qwen vision tower of family's MLX configuration
    (mlx_config), name: (dtype, shape), under prefix, each the engine binds
    (VisionLoader.cpp qwenPlan) in BF16; with quantized, the suffix of the
    scales a quantized module keeps beside its packed weight (.scales,
    .weight_scale or .weight_scale_inv), every linear module's weight packed
    beside them."""
    vision = mlx_config(family)["vision_config"]
    hidden, side = vision["hidden_size"], vision["patch_size"]
    merged = hidden * vision["spatial_merge_size"] ** 2
    tensors = {}

    def linear(name, rows, columns):
        tensors[prefix + name + ".weight"] = (
            ("U32", [rows, columns // 8]) if quantized else ("BF16", [rows, columns])
        )
        if quantized:
            tensors[prefix + name + quantized] = ("BF16", [rows, columns // 64])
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
    """An MLX repository of family's target: its MLX config.json, with
    changes to its text model's keys (text_config, or a flat config's own),
    tokenizer files and weights: one shard's header of every tensor of the
    language model of a real checkpoint of the family's
    (safetensors_tensors), without their data."""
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
    """family's MLX target at root (mlx_target) split into an index's shards
    in place of its one model.safetensors: each tensor shards names in the
    shard it names (a tower's, of no language model tensor, as tower gives
    its dtype and shape, else one BF16 value), and every other tensor of the
    language model (safetensors_tensors) in the shard rest, each shard the
    header of its tensors without their data."""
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


# A tokenizer release (families.TokenizerRelease) the tests give a family:
# its repository at a commit, whose tiktoken tokenizer is TIKTOKEN_FILES, and
# whose tokenizers add the tokens ADDED_TOKENS.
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
    """An MLX repository of family's target that holds only a tiktoken
    tokenizer, as a checkpoint of Qwen4's release that leaves out
    tokenizer-compat/ does: TIKTOKEN_FILES, but for files (name -> bytes,
    or None to leave one out)."""
    mlx_target(root, family)
    (root / "tokenizer.json").unlink()
    (root / "tokenizer_config.json").unlink()
    for name, content in (TIKTOKEN_FILES | (files or {})).items():
        if content is not None:
            (root / name).write_bytes(content)
    return root


def tokenizer_release(root):
    """RELEASE's repository: its tiktoken tokenizer at its root, and a
    transformers tokenizer, whole, in tokenizer-compat/."""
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
    """A DFlash2 release of family's draft: its config.json, with changes
    (dotted keys), and weights."""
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


# The GGUF specification's token types (llama_token_type), stated
# independently of the reader under test.
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
# GGML tensor types (ggml_type).
GGML = {
    "F32": 0,
    "F16": 1,
    "Q5_0": 6,
    "Q5_1": 7,
    "Q8_0": 8,
    "Q8_1": 9,
    "Q2_K": 10,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "IQ2_XXS": 16,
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
    """A GGUF header of the values and the tensors' (name, GGML type), each
    tensor 256 values without data: the metadata reader reads no more."""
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
    its n-gram table in the second, whose headers alone were read."""
    return [
        (name, extents, GGML[kind])
        for name, (kind, extents) in family_config(family, tensors).items()
    ]


def write_target(path, values, tensors):
    """A GGUF header of the values and the tensors' (name, extents, GGML
    type) without data, as tensor_table lists them."""
    table = [(name, extents, kind, b"") for name, extents, kind in tensors]
    return fixture_files.write_gguf(path, values, table)


def fixture(*, native=False, family=MOE, metadata="gguf-metadata.json"):
    """A GGUF's metadata of family's (Qwen3.6-35B-A3B's by default): its
    architecture's (of the fixture `metadata`) and a tokenizer's, native=True
    of Qwen's vocabulary size."""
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


# ISTA-DASLab's Qwen4-35B-A3B GSQ-RCO repository: a build's first part at the
# root, and its last part, the n-gram table every build shares, in ngram/ at
# BF16 and Q8_0.
ISTA = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_FIRST = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
ISTA_TABLES = {t: f"ngram/Qwen4-35B-A3B-ngram-{t}.gguf" for t in ("BF16", "Q8_0")}


def ista_qwen4(root):
    """ISTA at root: the IQ3_XXS build's first part, of the Qwen4-35B-A3B
    fixture's tensors but its n-gram table, and the table at each type."""
    tensors = tensor_table(QWEN4)
    [table] = [t for t in tensors if t[0] == "per_layer_token_embd.weight"]
    split = {"split.count": 2, "split.tensors.count": len(tensors)}
    (root / "ngram").mkdir(parents=True)
    first = fixture(native=True, family=QWEN4) | split | {"split.no": 0}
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
    """The engine's preparation of each tower the test installs (its
    vision-check, upstream.check_vision), which the fixtures' towers, a few
    tensors' headers, would fail: accepted until the test ends. A test of
    the check patches upstream.check_vision again, or calls it."""
    test.enterContext(mock.patch.object(upstream, "check_vision"))


def glimmer_vision_fixture():
    """The metadata of llama.cpp's muse-glimmer projector of Muse Glimmer's
    tower, as its converter writes it (no spatial merge: llama.cpp's 2)."""
    return {
        "general.architecture": "clip",
        "clip.projector_type": "muse-glimmer",
        "clip.has_vision_encoder": True,
        "clip.vision.block_count": 50,
        "clip.vision.embedding_length": 1536,
        "clip.vision.attention.head_count": 16,
        "clip.vision.feed_forward_length": 8960,
        "clip.vision.projection_dim": 6656,
        "clip.vision.patch_size": 14,
        "clip.vision.attention.layer_norm_epsilon": 1e-5,
        "clip.vision.image_mean": [0.5] * 3,
        "clip.vision.image_std": [0.5] * 3,
    }


def glimmer_15_vision_fixture():
    """The metadata of unsloth's BF16 projector of Muse Glimmer 1.5's tower
    (Muse-Glimmer-1.5-30B-GGUF's mmproj-Muse-Glimmer-1.5-30B-BF16.gguf): the
    same tower, its projector type versioned with the model and under
    clip.vision's key, and the merge and image side it states (896 over the
    14-pixel patches merged 2x2, the position grid the table states)."""
    return {
        "general.architecture": "clip",
        "clip.vision.projector_type": "muse-glimmer-1.5",
        "clip.has_vision_encoder": True,
        "clip.vision.block_count": 50,
        "clip.vision.embedding_length": 1536,
        "clip.vision.attention.head_count": 16,
        "clip.vision.feed_forward_length": 8960,
        "clip.vision.projection_dim": 6656,
        "clip.vision.patch_size": 14,
        "clip.vision.attention.layer_norm_epsilon": 1e-5,
        "clip.vision.image_size": 896,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.image_mean": [0.5] * 3,
        "clip.vision.image_std": [0.5] * 3,
    }


def glimmer_projector_tensors():
    """The tensors of a muse-glimmer projector its configuration reads,
    (name, extents innermost first, GGML type): its two-frame patch
    embedding summed into one (F32), its 32 x 32 position table and its
    adapter's first matrix (BF16)."""
    return [
        ("v.patch_embd.weight", [14, 14, 3, 1536], GGML["F32"]),
        ("v.position_embd.weight", [1536, 1024], GGML["BF16"]),
        ("mm.0.weight", [6144, 4096], GGML["BF16"]),
    ]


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


def http_error(status, kind=HfHubHTTPError, missing="Revision"):
    """A Hub refusal of status, as huggingface_hub raises it: kind, by the
    Hub's error code (RepositoryNotFoundError for a repository it does not
    have, RevisionNotFoundError for a revision its repository lacks)."""
    request = httpx.Request("GET", "https://huggingface.co/api/models/owner/model")
    return kind(
        f"{status} Client Error.\n\n{missing} Not Found for url: {request.url}.",
        response=httpx.Response(status, request=request),
    )


def missing_repository():
    """The Hub's answer, to a signed-in request, for a repository it does not
    have."""
    return http_error(404, RepositoryNotFoundError, "Repository")


def missing_revision():
    """The Hub's answer for a revision a repository lacks."""
    return http_error(404, RevisionNotFoundError)


def listing(directory):
    return sorted(
        p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()
    )


class FakeHub:
    """The Hub as huggingface_hub presents it to the installer: repositories
    whose branches name commits, and downloads that fill the test's Hub cache
    as huggingface_hub does, with snapshots of only the files requested, each
    a link to its blob (link_blob). It patches huggingface_hub for the test's
    duration, and keeps the records of whose each pin is beside the test's
    Hub cache (pin_owners), not in the account's Application Support."""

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

    def snapshot(self, repo_id, commit):
        return self.cache / hub.folder_name(repo_id) / "snapshots" / commit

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
        self, repo_id, *, revision, allow_patterns, max_workers, tqdm_class=None
    ):
        for name in allow_patterns:
            self.fetch(repo_id, name, revision)
        return str(self.snapshot(repo_id, revision))

    def hf_hub_download(
        self, repo_id, filename, *, revision, cache_dir=None, tqdm_class=None
    ):
        cache = Path(cache_dir) if cache_dir is not None else None
        return str(self.fetch(repo_id, filename, revision, cache))

    def try_to_load_from_cache(self, repo_id, filename, *, revision):
        path = self.snapshot(repo_id, revision) / filename
        return str(path) if path.is_file() else None

    def open(self, path, mode, *, revision, block_size):
        owner, name, filename = path.split("/", 2)
        self.range_reads.append(path)
        return (self.remote / owner / name / revision / filename).open(mode)


def fake_hub(test, cache, *, target=DENSE, commit="a" * 40):
    """A FakeHub publishing MODEL at commit on main and the DFlash2 draft
    released for each family at DRAFT_COMMIT on main."""
    fake = FakeHub(test, cache)
    fake.publish(MODEL, commit, lambda p: mlx_target(p, target))
    for family in families.FAMILIES:
        fake.publish(family.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, family))
    return fake


def blob_id(path):
    """The name of the file at path in a Hub cache's blobs/, as FakeHub lists
    it: its Git blob SHA-1, the Hub's blob ID of a file outside LFS. Files of
    the same content share one blob."""
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def link_blob(entry, blob):
    """Make entry, a file of a snapshot, a relative symbolic link to blob, as
    huggingface_hub links a snapshot's files to their blobs."""
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.unlink(missing_ok=True)
    entry.symlink_to(os.path.relpath(blob, entry.parent))


def cached_snapshot(cache, repo_id, commit, build):
    """repo_id at commit as a download leaves it in the Hub cache: a snapshot
    of only the files downloaded, each a link to its blob."""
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
    """The bytes of the blobs in the Hub cache, of repo_id's or every
    repository's."""
    folders = [cache / hub.folder_name(repo_id)] if repo_id else cache.glob("models--*")
    return sum(
        blob.stat().st_size
        for folder in folders
        for blob in (folder / "blobs").glob("*")
    )


def pins(cache):
    return sorted(ref.name for ref in cache.glob("*/refs/splash/*/*"))


def pin_owners(cache):
    """Where a test whose Hub cache is cache keeps the records of whose each
    pin is (hub.PIN_OWNERS)."""
    return cache.parent / "pin-owners"
