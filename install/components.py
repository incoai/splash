"""Standalone components the app passes to the installer as local folders.

Check the component itself here. The engine checks it against the selected
target when the two are used together.
"""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from . import assembly, hub, models, upstream

INDEX = "model.safetensors.index.json"


def _manifest(snapshot, kind, prefix):
    # Outside snapshots and refs, so neither the engine nor Hub pruning
    # treats our record as a model file or a branch.
    key = hashlib.sha256(f"{kind}/{prefix}".encode()).hexdigest()
    return snapshot.parent.parent / ".splash-components" / f"{snapshot.name}-{key}"


def _read_manifest(manifest):
    """The records a component's manifest holds of its files, each as this
    release writes it (assembly.current_file_record), one an earlier release
    wrote too; an entry of another shape stays as it is, for _cached to
    check the file against."""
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


def _metadata(path):
    # A shared Hub cache must not record an absolute path.
    metadata = assembly.file_metadata(path)
    del metadata["path"]
    return metadata


def _repair(repo, name, old):
    """Replace only a corrupt file of this exact commit. Never unlink the
    old blob or follow a stray link when writing to the shared cache."""
    from filelock import FileLock
    from huggingface_hub import hf_hub_download

    repo._require(name)
    size, digest = repo.sizes.get(name, (None, None))
    if not (models.is_hex_digest(digest, 40) or models.is_hex_digest(digest, 64)):
        raise models.ModelError(f"cannot verify {name} at {repo.revision}")
    root = hub.folder(repo.name)
    entry = hub.snapshot(repo.name, repo.revision) / name
    blob = root / "blobs" / digest
    lock = root.parent / ".locks" / root.name / f"{digest}.lock"

    pinned = old.get("digest") if isinstance(old, dict) else None

    def matches(path):
        if not path.is_file() or path.stat().st_size != size:
            return False
        actual = assembly.checked_sha256(path, digest)
        return actual is not None and (
            not models.is_hex_digest(pinned, 64) or actual == pinned
        )

    with FileLock(lock, mode=0o664):
        # SIGTERM ends the installer without running thread finalizers.
        # Only this digest's lock holder can own one of these staging dirs.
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
                sizes = [(size, digest)]
                blobs = Path(cache) / root.name / "blobs"
                with hub._download_progress(repo.name, blobs, sizes, sizes) as counted:
                    fresh = Path(
                        hf_hub_download(
                            repo.name,
                            name,
                            revision=repo.revision,
                            cache_dir=cache,
                            tqdm_class=counted,
                        )
                    ).resolve()
                    if not matches(fresh):
                        raise models.ModelError(f"content hash mismatch for {name}")
                    blob.parent.mkdir(exist_ok=True)
                    os.replace(fresh, blob)
            if entry.parent.is_dir() and entry.resolve() != blob.resolve():
                link = Path(cache) / "link"
                link.symlink_to(os.path.relpath(blob, entry.parent))
                os.replace(link, entry)


def _files(repo, kind, prefix):
    # Check the small config before fetching any weights. In particular,
    # a target can have the same checkpoint filenames as a draft.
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
    if models.read_json(repo.file(config)).get("architectures") != [
        "DFlash2DraftModel"
    ]:
        raise models.ModelError(f"{repo.name} is not a DFlash2 draft")
    weights = upstream._weight_files(repo)
    if upstream.DRAFT_MASK_EMBEDDING in repo.files:
        weights.add(upstream.DRAFT_MASK_EMBEDDING)
    return config, weights


def _draft_types(config):
    # The engine checks each projection's shape and matching planes against
    # the selected target. A regular draft still requires BF16 throughout.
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


def _check_weights(path, kind, config):
    # safe_open checks the header and payload bounds. Inspect only tensor
    # metadata, without materializing the matrices or requiring PyTorch.
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="np") as file:
            names = file.keys()
            if not names:
                raise models.ModelError(f"no tensors in {path.name}")
            if kind == "draft":
                types = _draft_types(config)
                for name in names:
                    dtype = types.get(name.rpartition(".")[2], "BF16")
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
    metadata = _metadata(path)
    if assembly.unchanged(metadata, old):
        return old
    previous = old.get("digest") if isinstance(old, dict) else None
    expected = digest or previous
    if not old and not expected:
        actual = models.sha256(path)
    else:
        actual = assembly.checked_sha256(path, expected)
        if actual is None or (
            models.is_hex_digest(previous, 64) and actual != previous
        ):
            raise models.ModelError(f"damaged {path.name}")
    return metadata | {"digest": actual}


def _names(repo, kind, config, weights):
    names = {config, *weights}
    if kind == "draft" and INDEX in repo.files:
        names.add(INDEX)
    return names


def _cached(repo, kind, prefix, record):
    # A local listing cannot distinguish a missing optional mask from
    # a release that never supplied one. Require the entire previous set.
    for filename, old in record.items():
        record[filename] = _verified_record(repo.file(filename), old)
    config, weights = _files(repo, kind, prefix)
    for filename in _names(repo, kind, config, weights) - record.keys():
        path = repo.file(filename)
        blob = path.resolve()
        digest = blob.name if blob.parent.name == "blobs" else None
        entry = _verified_record(path, None, digest)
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
        # The Hub reuses a cached blob even when its snapshot link is gone.
        # Check both before letting it restore the link.
        if not repo.listed:
            return
        for filename in names & repo.files:
            path = hub.snapshot(name, repo.revision) / filename
            old = record.get(filename)
            if not os.path.lexists(path):
                _, digest = repo.sizes.get(filename, (None, None))
                if not (
                    models.is_hex_digest(digest, 40) or models.is_hex_digest(digest, 64)
                ):
                    continue
                path = hub.folder(name) / "blobs" / digest
                if not os.path.lexists(path):
                    continue
            if not (path.is_file() and assembly.unchanged(_metadata(path), old)):
                hub._interruptible(_repair, repo, filename, old)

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
        # A concurrent writer can change a blob while the Hub restores a
        # missing link. Never bless new timestamps on the blob name alone.
        verified = {}
        for filename, path in files.items():
            if not path.is_file():
                raise models.ModelError(f"missing {filename} in {source}; retry")
            _, digest = repo.sizes.get(filename, (None, None))
            old = record.get(filename)
            if old or models.is_hex_digest(digest, 40):
                verified[filename] = _verified_record(path, old, digest)
            else:
                entry = assembly.file_record(path)
                del entry["path"]
                verified[filename] = entry

    # Serialize only publication with a model removal. A removal during the
    # download may have taken files of this same snapshot, so check them now.
    models_root.mkdir(parents=True, exist_ok=True)
    with models.installation_lock(models_root):
        for filename, path in files.items():
            if not path.is_file() or not assembly.unchanged(
                _metadata(path), verified[filename]
            ):
                raise models.ModelError(
                    f"missing or changed {filename} in {source}; retry"
                )
        for filename in weights:
            _check_weights(files[filename], kind, files[config])
        # The app keeps this exact directory, not a moving branch. Let the
        # directory itself own the pin: a later version may still be used
        # alongside this one, and removing the Hub snapshot retires its owner.
        folder = files[config].parent.resolve()
        snapshot = hub.snapshot(name, repo.revision)
        hub.repair_pins(folder, [(snapshot, name)])
        manifest = _manifest(snapshot, kind, prefix)
        content = json.dumps(verified, sort_keys=True)
        try:
            if not manifest.is_file() or manifest.read_bytes() != content.encode():
                hub._publish(manifest, content)
        except OSError as error:
            models.warn(f"cannot record component files: {error}")
        return folder
