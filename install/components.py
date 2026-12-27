"""Standalone components the app passes to the installer as local folders."""

import copy
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from . import assembly, hub, models, upstream

INDEX = "model.safetensors.index.json"


def _manifest(snapshot, kind, prefix):
    # Outside snapshots and refs, which the engine and Hub pruning read.
    key = hashlib.sha256(f"{kind}/{prefix}".encode()).hexdigest()
    return snapshot.parent.parent / ".splash-components" / f"{snapshot.name}-{key}"


def _read_manifest(manifest):
    """The file records in this release's form; an entry of another shape stays."""
    return {
        name: assembly.current_file_record(entry) if isinstance(entry, dict) else entry
        for name, entry in models.read_json(manifest).items()
    }


def pinned_adapter(snapshot, folder):
    """Only a standalone LoRA download owns a subfolder of its snapshot."""
    prefix = folder.relative_to(snapshot).as_posix() + "/"
    names = {prefix + name for name in assembly.LORA_FILES}
    record = models.read_json(_manifest(snapshot, "lora", prefix))
    return record.keys() == names and all((snapshot / name).is_file() for name in names)


def _record(path, old=None):
    # No absolute path: the Hub cache may be shared.
    keys = assembly.FILE_RECORD_KEYS - {"path"}
    previous = None
    if isinstance(old, dict) and old.keys() == keys:
        previous = dict(old, path=str(path.absolute()))
    entry = assembly.file_record(path, previous)
    del entry["path"]
    return entry


def _repair(repo, name):
    """Replaces a corrupt file; never unlinks the old blob or follows a stray link."""
    from filelock import FileLock

    repo._require(name)
    size, digest = repo.sizes.get(name, (None, None))
    if not models.is_hex_digest(digest, 40, 64):
        raise models.ModelError(f"cannot verify {name} at {repo.revision}")
    root = hub.folder(repo.name)
    entry = hub.snapshot(repo.name, repo.revision) / name
    blob = root / "blobs" / digest
    lock = root.parent / ".locks" / root.name / f"{digest}.lock"

    def matches(path):
        return (
            path.is_file()
            and path.stat().st_size == size
            and assembly._digest_of(path, digest) == digest
        )

    with FileLock(lock, mode=0o664):
        # Left by a killed installer; only this digest's lock holder can own one.
        prefix = f".splash-repair-{digest}-"
        for stale in root.glob(prefix + "*"):
            if stale.is_dir() and not stale.is_symlink():
                with models.freeing():
                    shutil.rmtree(stale)
        if not entry.is_symlink() and matches(entry):
            return
        with tempfile.TemporaryDirectory(dir=root, prefix=prefix) as cache:
            if blob.is_symlink() or not matches(blob):
                hub._require_room(blob.parent, size)
                sizes, apart = [(size, digest)], copy.copy(repo)
                apart.cache = cache
                with hub._download_progress(
                    repo.name, apart.blobs, sizes, sizes
                ) as counted:
                    fresh = Path(hub._fetch(apart, [name], counted), name).resolve()
                    if not matches(fresh):
                        raise models.ModelError(f"content hash mismatch for {name}")
                    blob.parent.mkdir(exist_ok=True)
                    os.replace(fresh, blob)
            if entry.parent.is_dir() and entry.resolve() != blob.resolve():
                link = Path(cache) / "link"
                link.symlink_to(os.path.relpath(blob, entry.parent))
                os.replace(link, entry)


def _files(repo, kind, prefix):
    # The config first: a target can have the same checkpoint filenames as a draft.
    if kind == "lora":
        config, weights = (prefix + name for name in assembly.LORA_FILES)
        if missing := {config, weights} - repo.files:
            raise models.ModelError(
                f"{repo.name} lacks PEFT LoRA files: {', '.join(sorted(missing))}"
            )
        if models.read_json(repo.file(config)).get("peft_type") != "LORA":
            raise models.ModelError(f"{repo.name} is not a PEFT LoRA adapter")
        return config, {weights}

    config = "config.json"
    draft = models.read_json(repo.file(config))
    if draft.get("architectures") == ["Qwen4DSpine2DraftModel"]:
        _check_dspine2(draft)
        return config, upstream._weight_files(repo)
    if draft.get("architectures") != ["DFlash2DraftModel"]:
        raise models.ModelError(f"{repo.name} is not a DFlash2 draft or Qwen4 DSpine2 draft")
    weights = upstream._weight_files(repo)
    if upstream.DRAFT_MASK_EMBEDDING in repo.files:
        weights.add(upstream.DRAFT_MASK_EMBEDDING)
    return config, weights


def _check_dspine2(draft):
    # The b8 checkpoint uses separate auxiliary taps and QSA cache layers.
    # Do not dispatch on dflash_config: both architectures can contain it.
    spine = draft.get("dspine2_config")
    if not isinstance(spine, dict) or draft.get("quantization_config") is not None:
        raise models.ModelError("expected Qwen4 DSpine2-b8 configuration")
    block = {"block_size": 8, "num_proposals": 7}
    model = {**block, "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5}
    layout = {
        **block,
        "version": 2,
        "target_layer_ids": [19, 23, 27, 31, 35],
        "qsa_target_layers": [23, 27, 31, 35, 39],
        "gdn_layer_map": [None, None, 34, 34, 38],
        "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
    }
    for section, expected in ((draft, model), (spine, layout)):
        for key, value in expected.items():
            if section.get(key) != value:
                raise models.ModelError(f"unsupported Qwen4 DSpine2-b8 {key}")


def _draft_types(config):
    # The engine checks shapes against the target. A regular draft is BF16 throughout.
    quant = models.read_json(config).get("quantization_config")
    if quant is None:
        return {}
    if not (
        isinstance(quant, dict)
        and quant.get("quant_method") == "fractional_q4"
        and quant.get("bits") == 4
        and quant.get("group_size") == 256
        and quant.get("format") in (None, "packed")
    ):
        raise models.ModelError("unsupported DFlash2 draft quantization")
    return {"weight_packed": "U8", "weight_scale": "F16", "weight_offset": "F16"}


def _spine_types():
    types = {
        'bridge.core_ids': 'I64', 'bridge.cluster_token_ids': 'I32',
        'bridge.cluster_is_novel': 'BOOL', 'bridge.cluster_valid_mask': 'BOOL',
        'layer_fusion_weights': 'F32',
    }
    for field in ('gate_biases', 'raw_inv_temp', 'read_res_scales', 'rec_gate_biases',
                  'steer_scales', 'write_scales'):
        types['bridge.' + field] = 'F32'
    for i in range(5):
        types[f'layers.{i}.qsa_reader.sink_logits'] = 'F32'
        if i >= 2:
            for field in ('base_scale', 's_down.bias', 's_down.weight'):
                types[f'layers.{i}.clsm_gate.{field}'] = 'F32'
        if i >= 3:
            for field in ('A_log', 'dt_bias'):
                types[f'layers.{i}.gdn_reader.{field}'] = 'F32'
    return types


def _check_weights(path, kind, config):
    # safe_open checks the header and payload bounds; only metadata is read.
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="np") as file:
            names = file.keys()
            if not names:
                raise models.ModelError(f"no tensors in {path.name}")
            if kind == "draft":
                spine = models.read_json(config).get('architectures') == ['Qwen4DSpine2DraftModel']
                types = _spine_types() if spine else _draft_types(config)
                for name in names:
                    dtype = types.get(name if spine else name.rpartition(".")[2], "BF16")
                    if file.get_slice(name).get_dtype() != dtype:
                        raise models.ModelError(
                            f"expected {dtype} for draft tensor {name} in {path.name}"
                        )
            else:
                for side in ("A", "B"):
                    if not any(n.endswith(f".lora_{side}.weight") for n in names):
                        raise models.ModelError(
                            f"missing LoRA {side} weights in {path.name}"
                        )
    except SafetensorError as error:
        raise models.ModelError(f"invalid {path.name}: {error}") from error


def _verified_record(path, old, digest=None):
    current = _record(path, old)
    if old and current != old:
        if not digest and isinstance(old, dict):
            digest = old.get("digest")
        if not isinstance(digest, str) or assembly._digest_of(path, digest) != digest:
            raise models.ModelError(f"damaged {path.name}")
    return current


def _names(repo, kind, config, weights):
    names = {config, *weights}
    if kind == "draft" and INDEX in repo.files:
        names.add(INDEX)
    return names


def _cached(repo, kind, prefix, record):
    # A listing cannot tell a missing optional mask from one never supplied.
    for filename, old in record.items():
        record[filename] = _verified_record(repo.file(filename), old)
    config, weights = _files(repo, kind, prefix)
    for filename in _names(repo, kind, config, weights) - record.keys():
        # file_record hashes ordinary files but takes a Hub blob's digest from its name.
        path = repo.file(filename)
        entry = _record(path)
        digest = entry["digest"]
        if (
            path.resolve().name == digest
            and assembly._digest_of(path, digest) != digest
        ):
            raise models.ModelError(f"damaged {path.name}")
        if filename in weights:
            _check_weights(path, kind, repo.file(config))
        record[filename] = entry
    return config, weights


def _resolve(name, kind, prefix):
    revision = None
    record = {}
    config = prefix + assembly.LORA_FILES[0] if kind == "lora" else "config.json"
    for commit in hub._cached_commits(name, None, None):
        manifest = _manifest(hub.snapshot(name, commit), kind, prefix)
        try:
            if manifest.is_file():
                revision = commit
                record = _read_manifest(manifest)
            repo = hub.Repository.cached(name, commit)
            if config in repo.files:
                revision = commit
            return repo, *_cached(repo, kind, prefix, record), record
        except models.ModelError as error:
            problem = error

    repo = hub.Repository.resolve(name, revision=revision)
    if revision and repo.revision != revision:
        raise models.ModelError(f"the Hub did not return {name} at {revision}")
    if repo.unreachable_reason and revision:
        raise models.ModelError(
            f"could not reach the Hub ({repo.unreachable_reason}): {problem}",
            kind=repo.unreachable_kind,
        ) from problem

    def repair(names):
        # The Hub reuses a cached blob even when its snapshot link is gone: check both.
        if not repo.listed:
            return
        for filename in names & repo.files:
            path = hub.snapshot(name, repo.revision) / filename
            old = record.get(filename)
            if not os.path.lexists(path):
                _, digest = repo.sizes.get(filename, (None, None))
                if not models.is_hex_digest(digest, 40, 64):
                    continue
                path = hub.folder(name) / "blobs" / digest
                if not os.path.lexists(path):
                    continue
            if not (old and path.is_file() and _record(path, old) == old):
                hub._interruptible(_repair, repo, filename)

    try:
        repair({config} if kind == "lora" else {config, INDEX})
        config, weights = _files(repo, kind, prefix)
        repair(weights)
        return repo, config, weights, record
    except models.ModelError as error:
        if not repo.unreachable_reason:
            raise
        raise models.ModelError(
            f"could not reach the Hub ({repo.unreachable_reason}): {error}",
            kind=repo.unreachable_kind,
        ) from error


def fetch(kind, source, models_root):
    """Fetch one component and return its immutable local folder."""
    name, colon, folder = source.partition(":")
    models.validate_repo_id(name)
    if colon and (
        kind != "lora"
        or not models.is_safe_path(folder)
        or ":" in folder
        or not all(part.strip() for part in folder.split("/"))
    ):
        raise models.ModelError(
            "expected owner/repo, or owner/repo:folder for a PEFT LoRA adapter"
        )
    prefix = folder + "/" if folder else ""
    with hub.as_model_errors(f"cannot fetch {source}"):
        repo, config, weights, record = _resolve(name, kind, prefix)
        files = repo.download(_names(repo, kind, config, weights))
        # A concurrent writer can change a blob meanwhile: never trust its name alone.
        verified = {}
        for filename, path in files.items():
            if not path.is_file():
                raise models.ModelError(f"missing {filename} in {source}; retry")
            _, digest = repo.sizes.get(filename, (None, None))
            verified[filename] = _verified_record(path, record.get(filename), digest)

    # A removal during the download may have taken files of this snapshot: check again.
    models_root.mkdir(parents=True, exist_ok=True)
    with models.installation_lock(models_root):
        for filename, path in files.items():
            if (
                not path.is_file()
                or _record(path, verified[filename]) != verified[filename]
            ):
                raise models.ModelError(
                    f"missing or changed {filename} in {source}; retry"
                )
        for filename in weights:
            _check_weights(files[filename], kind, files[config])
        # The directory owns the pin: a later version may be used alongside.
        folder = files[config].parent.resolve()
        snapshot = hub.snapshot(name, repo.revision)
        hub.repair_pins(folder, [(snapshot, name)])
        manifest = _manifest(snapshot, kind, prefix)
        try:
            hub._publish(manifest, json.dumps(verified, sort_keys=True))
        except OSError as error:
            models.warn(f"cannot record component files: {error}")
        return folder
