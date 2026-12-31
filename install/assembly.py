"""Assemblies: the directories upstream models are served from.

An assembly is models/.resolved/<SHA-256 of its record>: links to its source
snapshots' files (hub.py) and to metadata derived from a GGUF
(models/.metadata/<key>), and model.json, the record naming its sources and
the identity of every linked file. It never changes once published.
Selection links name assemblies, each by a path from its own folder; one that
no selection links and no server holds is collected.

The paths an assembly links, and what reads each:
  config.json            the target configuration: the MLX config.json, or
                         the one derived from the GGUF (ModelDescriptor.mm
                         inspectSourceModel)
  target/<shard>         the MLX safetensors shards except those holding only
                         a vision tower's tensors (SafetensorsCheckpoint.mm;
                         the engine's model-check names a tower's prefixes)
  target/<name>.gguf     the GGUF target, or the parts of a split one
                         (GgufTarget.cpp findTargetGgufs)
  tokenizer/config.json  the same configuration again, from which the
                         server's AutoTokenizer.from_pretrained chooses the
                         tokenizer class
  tokenizer/<file>       the MLX tokenizer files, or tokenizer.json,
                         tokenizer_config.json and chat_template.jinja derived
                         from the GGUF (server.py main), or, for an MLX
                         target that holds only a tiktoken tokenizer, its
                         family's release's tokenizer-compat/ files, a third
                         source the record names ("tokenizer")
  draft/config.json, draft/<name>.safetensors
                         the DFlash2 checkpoint (ModelDescriptor.mm,
                         DraftCheckpoint.cpp), with the mask token's
                         embedding, draft/mask_embedding.safetensors, when
                         the release ships one
  vision/<shard>         the MLX shards holding a vision tower's tensors
                         (VisionLoader.cpp, through SafetensorsCheckpoint.mm)
  vision/mmproj.gguf     the GGUF vision projector (VisionLoader.cpp)
  lora/adapter_config.json, lora/adapter_model.safetensors
                         a PEFT LoRA adapter the engine applies to the
                         target as it runs (ModelDescriptor.mm,
                         LoraAdapter.cpp)
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import secrets
import shutil
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path

from . import families, gguf, hub, models

# What the name of a component selection begins with (component_link).
COMPONENTS = "components-"
GGUF_VISION = "vision/mmproj.gguf"
LORA_FILES = ("adapter_config.json", "adapter_model.safetensors")
LORA_INDEX = "adapter_model.safetensors.index.json"
LORA_SIDECARS = {
    "splash_base_binding.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
}


def lora_names(names, read_index):
    """Files visible to adapter admission, including any unsupported sidecars."""
    names = set(names)
    weights = {name for name in names if name.endswith(".safetensors")}
    if LORA_INDEX in names:
        index = models.read_json(read_index(LORA_INDEX))
        mapping = index.get("weight_map")
        if (
            not isinstance(mapping, dict)
            or not mapping
            or any(
                not isinstance(tensor, str)
                or not tensor
                or not isinstance(shard, str)
                or not shard
                or "/" in shard
                or "\\" in shard
                or shard in {".", ".."}
                or not shard.endswith(".safetensors")
                for tensor, shard in mapping.items()
            )
        ):
            raise models.ModelError(f"invalid {LORA_INDEX} weight_map")
        if set(mapping.values()) != weights:
            raise models.ModelError(f"{LORA_INDEX} does not match the adapter shards")
    if not weights:
        raise models.ModelError(
            "missing adapter_model.safetensors or adapter weight shards"
        )
    return (
        weights
        | (names & (LORA_SIDECARS | {"adapter_config.json", LORA_INDEX}))
        | {name for name in names if name.endswith(".py")}
    )


TARGET_FORMATS = ("mlx-affine", "gguf")
VISION_FORMATS = ("none", "safetensors", "gguf")
RECORD_KEYS = {
    "version",
    "model",
    "family",
    "target_format",
    "vision_format",
    "sources",
    "files",
}
# A record may also hold why it has no tower, families.TOWER_SOURCES as it was looked for,
# whether --weights auto loads any weight otherwise and its template's efforts.
OPTIONAL_RECORD_KEYS = {
    "vision_unavailable",
    "tower_sources",
    "quantizable_weights",
    "reasoning",
}
FILE_RECORD_KEYS = {"path", "bytes", "mtime_ns", "digest"}
# An earlier release also recorded each file's change time, which its
# records are read without (current_file_record).
FORMER_FILE_KEYS = {"ctime_ns"}


def build(models_root: Path, record, files, current=None) -> Path:
    """The assembly of record and files (assembly path -> source): current where it
    records the same, so that the persistent cache's namespace holds, else built."""
    if current is not None:
        kept = selected(current)
        with suppress(models.ModelError, OSError):
            if verify(kept) == record:
                return kept
    encoded = models.json_bytes(record)
    base_record = record | {
        "files": {
            name: entry
            for name, entry in record["files"].items()
            if not name.startswith("lora/")
        }
    }
    base_encoded = models.json_bytes(base_record) if base_record != record else None

    def write(stage):
        link_files(files, stage)
        _write_durably(stage / "model.json", encoded)
        if base_encoded is not None:
            _write_durably(stage / "base-model.json", base_encoded)

    destination = models_root / ".resolved" / hashlib.sha256(encoded).hexdigest()
    _reuse_or_write(destination, write, verify)
    return destination


def link_files(files, folder):
    """Link each of files (assembly path -> source) at its path in folder."""
    for name, path in files.items():
        link = folder / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(path.absolute())


def _reuse_or_write(destination, write, check):
    """Reuse the entry at destination if check passes, else write it in a staging folder
    and rename; under the installation lock."""
    if destination.exists():
        try:
            check(destination)
            return
        except (models.ModelError, OSError) as error:
            print(f"Rebuilding the damaged {destination}: {error}", flush=True)
            shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=models.ENTRY_STAGING, dir=destination.parent))
    try:
        write(stage)
        os.rename(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    check(destination)


def _write_durably(path, data):
    """Write a file of an entry, on disk before the entry is published."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def file_record(path: Path, recorded=None):
    """What model.json records of a linked file; recorded gives the digest while path,
    size and modification time hold. Not the change time: attributes move it too."""
    stat = path.stat()
    record = {
        "path": str(path.absolute()),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if recorded and all(recorded[key] == value for key, value in record.items()):
        return record | {"digest": recorded["digest"]}
    return record | {"digest": _digest(path)}


def _digest(path):
    """A Hub cache file's blob name, the digest the Hub publishes for it; any other
    file's SHA-256."""
    blob = path.resolve()
    if blob.parent.name == "blobs" and models.is_hex_digest(blob.name, 40, 64):
        return blob.name
    return models.sha256(path)


def _digest_of(path, digest):
    """path's content digest in the scheme of digest (_digest)."""
    if len(digest) == 64:
        return models.sha256(path)
    size = path.stat().st_size
    return models.hash_file(path, hashlib.sha1(f"blob {size}\0".encode()))


def verify(assembly: Path, *, full=False):
    """The record of the assembly at assembly (an entry of .resolved, or a
    selection link to one) if it verifies: model.json has the shape build
    records, and each assembly path still links the file it records, with
    the recorded size and modification time (with full, the recorded
    content). Needs no Hub access."""
    record = models.read_json(assembly / "model.json")
    if not _well_formed(record):
        raise models.ModelError("invalid resolved model record")
    base_files = {
        name: entry
        for name, entry in record["files"].items()
        if not name.startswith("lora/")
    }
    # Stock assemblies without an explicit binding predate the base record.
    if base_files != record["files"] and (
        (assembly / "base-model.json").exists()
        or "lora/splash_base_binding.json" in record["files"]
    ):
        expected = models.json_bytes(record | {"files": base_files})
        if (assembly / "base-model.json").read_bytes() != expected:
            raise models.ModelError("invalid resolved base model record")
    # Compare the base record before dropping earlier releases' ctime_ns:
    # both manifests describe the original files in the original encoding.
    _normalize_files(record)
    verify_files(assembly, record["files"], full=full)
    return record


def verify_files(assembly, files, *, full=False, previous=None):
    """Check the links a start uses, hashing a retimed source once, and return the
    records checked for publication."""
    verified = {}
    for name, entry in files.items():
        path = assembly / name
        if path.is_symlink() and not path.exists():
            raise models.ModelError(f"{name} is gone from {Path(entry['path']).parent}")
        stat = path.stat()
        current = entry | {"mtime_ns": stat.st_mtime_ns}
        if (
            not path.is_symlink()
            or str(path.readlink()) != entry["path"]
            or stat.st_size != entry["bytes"]
            or (current != entry and previous is None)
        ):
            raise models.ModelError("resolved model file changed: " + name)
        if full or (current != entry and current != previous.get(name)):
            if _digest_of(path, entry["digest"]) != entry["digest"]:
                raise models.ModelError("source content hash mismatch: " + name)
        verified[name] = current
    return verified


def _read(assembly):
    """The record in the assembly, each file's as this release records it; None unless
    it has the shape build writes."""
    record = models.read_json(assembly / "model.json")
    if not _well_formed(record):
        return None
    _normalize_files(record)
    return record


def _normalize_files(record):
    record["files"] = {
        name: current_file_record(entry) for name, entry in record["files"].items()
    }


def current_file_record(entry):
    """A file's record as this release writes it: one an earlier release
    wrote without what this one no longer records (FORMER_FILE_KEYS)."""
    return {key: value for key, value in entry.items() if key not in FORMER_FILE_KEYS}


def _well_formed(record):
    gguf_target = record.get("target_format") == "gguf"
    sources = record.get("sources")
    files = record.get("files")
    return (
        set(record) - OPTIONAL_RECORD_KEYS
        == RECORD_KEYS | ({"metadata"} if gguf_target else set())
        and isinstance(record.get("vision_unavailable", ""), str)
        and type(record.get("tower_sources", 1)) is int
        and (
            "tower_sources" not in record
            or "vision_unavailable" in record
            or record.get("vision_format") != "none"
        )
        and isinstance(record.get("quantizable_weights"), bool | None)
        and isinstance(record.get("reasoning"), dict | None)
        and (
            "vision_unavailable" not in record or record.get("vision_format") == "none"
        )
        and type(record["version"]) is int
        and record["version"] == 1
        and isinstance(record["model"], str)
        and isinstance(record["family"], str)
        and record["target_format"] in TARGET_FORMATS
        and record["vision_format"] in VISION_FORMATS
        and (not gguf_target or models.is_hex_digest(record["metadata"], 64))
        and isinstance(sources, dict)
        and set(sources) - {"tokenizer"} == {"target", "draft"}
        and all(
            isinstance(source, dict)
            and set(source) == {"repo", "revision"}
            and isinstance(source["repo"], str)
            and (
                source["revision"] is None
                or models.is_hex_digest(source["revision"], 40)
            )
            for source in sources.values()
        )
        and isinstance(files, dict)
        and all(
            models.is_safe_path(name)
            and isinstance(entry, dict)
            and set(entry) - FORMER_FILE_KEYS == FILE_RECORD_KEYS
            and isinstance(entry["path"], str)
            and all(type(entry[key]) is int for key in ("bytes", "mtime_ns"))
            and models.is_hex_digest(entry["digest"], 40, 64)
            for name, entry in files.items()
        )
    )


def source_files(record):
    """The records of record's files but for local components, which never become
    Hub-owned just because they are in a subdirectory of a source's snapshot."""
    local_draft = record["sources"]["draft"]["revision"] is None
    for name, entry in record["files"].items():
        if name.startswith("lora/") or (local_draft and name.startswith("draft/")):
            continue
        yield entry


def lacks_files(record):
    """Whether a file the assembly was made of is gone, as the app looks for them
    (installedModels in Runtime.swift): a start derives a GGUF's metadata again."""
    return any(
        "/.metadata/" not in file["path"] and not os.path.exists(file["path"])
        for file in record["files"].values()
    )


def _snapshots(record):
    """(repository ID, commit) of each Hub source -> the snapshot its files lie in, by
    their paths: HF_HUB_CACHE may name another folder now."""
    sources = {
        (hub.folder_name(source["repo"]), source["revision"]): (
            source["repo"],
            source["revision"],
        )
        for source in record["sources"].values()
        if source["revision"] is not None
    }
    snapshots = {}
    for entry in source_files(record):
        path = hub.snapshot_of(entry["path"])
        key = path and (path.parent.parent.name, path.name)
        if key in sources:
            snapshots[sources[key]] = path
    return snapshots


def pins(record):
    """The Hub snapshots an assembly links files from, each with its repository ID."""
    return sorted((path, repo) for (repo, _), path in _snapshots(record).items())


def source(record, role):
    """An assembly's source, "target", "draft" or "tokenizer", read without the Hub from
    what the assembly links."""
    named = record["sources"][role]
    repo, revision = named["repo"], named["revision"]
    if revision is None:
        return hub.Repository.local_directory(repo)
    path = _snapshots(record).get((repo, revision))
    if path is None:
        raise models.ModelError(f"the installation links no file of {repo}@{revision}")
    return hub.Repository.cached(repo, revision, path)


def selected(link: Path) -> Path:
    """The assembly a selection link names, by its digest alone: the folders the
    link names before it may be the models root's as it was called then."""
    return link.parent.parent / ".resolved" / link.resolve().name


def relink(models_root: Path):
    """Link again, by a path from its own folder, each selection linked by the root's
    path, as up to 1.9.1, which a rename breaks."""
    links = models.selection_links(models_root)
    # A root that cannot be written, or a link removed meanwhile, stays as it is.
    with suppress(OSError):
        if any(link.readlink().is_absolute() for link in links):
            with models.installation_lock(models_root):
                for link in links:
                    if link.readlink().is_absolute() and selected(link).is_dir():
                        models.link_selection(link, selected(link))


def component_link(models_root: Path, base: Path) -> Path:
    """The selection of what a start made of base's assembly with a LoRA adapter or
    a local draft (local.py); its name tells whether that assembly is still linked."""
    return models_root / ".selections" / (COMPONENTS + selected(base).name)


def unlink_selection(link: Path):
    """Drop a selection, whose assembly no server holds, and its pins, which are
    looked up first: the link's name on disk names their owner (hub.pin_owner)."""
    record = recorded(link)
    snapshots = pins(record) if record else ()
    refs = [ref for path, _ in snapshots for ref in hub.pins_of(path, link)]
    link.unlink()
    for ref in refs:
        with models.freeing():
            hub.unpin(ref)


def recorded(link: Path):
    """The record of the assembly a selection link names, verified or not; None without
    one of the shape build writes."""
    try:
        return _read(link)
    except models.ModelError:
        return None


def reused(record, *, language_only=False, local_draft=False):
    """The files a start takes of an installation beside its own LoRA adapter or local
    draft, by assembly path."""
    return {
        name: entry
        for name, entry in record["files"].items()
        if not (language_only and name.startswith("vision/"))
        and not (local_draft and name.startswith("draft/"))
        and not name.startswith("lora/")
    }


def matches_hub_model(record, model):
    """Compare Hub IDs, including the GGUF variant, without changing the
    installed spelling used in the record, source paths or cache identity."""
    return (
        record["sources"]["target"]["revision"] is not None
        and record["model"].lower() == model.lower()
    )


def family(path: Path):
    """The family path's record names; None without a record, or for a family this
    release does not serve."""
    record = recorded(path)
    return record and families.named(record["family"])


def vocabulary(path: Path) -> int:
    """The vocabulary path serves: its draft's, which the engine refuses unless it is
    its target's."""
    size = models.read_json(Path(path) / "draft/config.json").get("vocab_size")
    if type(size) is not int or size <= 0:
        raise models.ModelError(f"{path}/draft/config.json names no vocabulary size")
    return size


def _metadata_inputs(files):
    """The assembly paths of the GGUF files the derived metadata comes from,
    in order: the target, then the vision projector."""
    targets = [
        n for n in sorted(files) if n.startswith("target/") and n.endswith(".gguf")
    ]
    return targets + ([GGUF_VISION] if GGUF_VISION in files else [])


def _metadata_key(sources):
    """The .metadata entry of these source records: their content, gguf.ADAPTER and the
    tokenizers library that writes tokenizer.json."""
    from importlib.metadata import version

    identity = {
        "sources": [{"bytes": s["bytes"], "digest": s["digest"]} for s in sources],
        "adapter": gguf.ADAPTER,
        "tokenizers": version("tokenizers"),
    }
    return hashlib.sha256(models.json_bytes(identity)).hexdigest()


def metadata_key(file_records):
    """The key of the metadata this release derives from an assembly's GGUF
    files, given each assembly path's file record."""
    return _metadata_key(
        [file_records[name] for name in _metadata_inputs(file_records)]
    )


def derived_metadata(models_root: Path, files, records):
    """The key and files, by assembly path, of the metadata derived from the GGUF files,
    once unless its entry is damaged; under the installation lock."""
    names = _metadata_inputs(files)
    inputs = [files[name] for name in names]
    sources = [records[path] for path in inputs]
    key = _metadata_key(sources)
    # A split target's metadata is its first file's (split order is name
    # order); the vision projector comes last.
    derive = [inputs[0]] + ([files[GGUF_VISION]] if GGUF_VISION in files else [])

    def write(stage):
        contents = gguf.derived_files(*derive)
        # A source written while it was read no longer has its record's times.
        current = [
            file_record(path, source)
            for path, source in zip(inputs, sources, strict=True)
        ]
        if current != sources:
            raise models.ModelError("GGUF source changed while reading metadata")
        for name, data in contents.items():
            _write_durably(stage / name, data)
        hashes = {
            name: hashlib.sha256(data).hexdigest() for name, data in contents.items()
        }
        _write_durably(stage / "files.json", models.json_bytes(hashes))

    entry = models_root / ".metadata" / key
    _reuse_or_write(entry, write, _check_metadata)
    derived = {name: entry / name for name in gguf.DERIVED_FILES}
    derived["tokenizer/config.json"] = entry / "config.json"
    return key, derived


def _check_metadata(entry):
    """Raise unless a metadata entry holds its files as its files.json lists them."""
    hashes = models.read_json(entry / "files.json")
    if set(hashes) != set(gguf.DERIVED_FILES):
        raise models.ModelError("invalid prepared GGUF metadata record")
    for name in gguf.DERIVED_FILES:
        if models.sha256(entry / name) != hashes[name]:
            raise models.ModelError("prepared GGUF metadata changed: " + name)


def hold_locked(assembly: Path):
    """Hold an assembly under its models root's installation lock."""
    record = (assembly / "model.json").open("rb")
    try:
        fcntl.flock(record, fcntl.LOCK_SH)
        return record
    except BaseException:
        record.close()
        raise


def hold(path: Path):
    """The assembly path names, and its model.json open under a shared lock, which keeps
    it from collect_garbage; a ModelError where it cannot be held."""
    resolved = path.resolve().parent
    if resolved.name != ".resolved":
        raise models.ModelError(f"{path} is not a model directory Splash prepared")
    models_root = resolved.parent
    try:
        with models.installation_lock(models_root):
            assembly = path.resolve(strict=True)
            record = hold_locked(assembly)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise models.ModelError(
            f"{path} names no model Splash prepared: prepare the model again"
        ) from error
    except OSError as error:
        raise models.ModelError(
            f"cannot hold {path} in {models_root}: {error}"
        ) from error
    return assembly, record


@contextmanager
def keeping(models_root: Path, paths):
    """Keep paths, there yet or not, from collect_garbage during the block, in which an
    installation downloads what it links beside them: an entry held as a server's names
    them. One a killed installer left goes as an assembly no server holds."""
    names = {str(n): {"path": str(path)} for n, path in enumerate(sorted(paths))}
    entry = models_root / ".resolved" / f"installing-{secrets.token_hex(8)}"
    models_root.mkdir(parents=True, exist_ok=True)
    with models.installation_lock(models_root):
        _reuse_or_write(
            entry,
            lambda stage: _write_durably(
                stage / "model.json", models.json_bytes({"files": names})
            ),
            lambda entry: None,
        )
        held = hold_locked(entry)
    try:
        yield
    finally:
        with models.installation_lock(models_root):
            held.close()
            shutil.rmtree(entry, ignore_errors=True)


def is_held(assembly: Path) -> bool:
    """Whether a server holds the assembly (hold), or an installation (keeping)."""
    try:
        with (assembly / "model.json").open("rb") as record:
            fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    return False


def collect_garbage(models_root: Path, *, removed=()) -> int:
    """Remove what no installation uses or server holds, under the installation lock, and
    return the bytes freed in the Hub cache; removed: assemblies whose files go outright."""
    resolved, derived = models_root / ".resolved", models_root / ".metadata"
    links = models.selection_links(models_root)
    # By their whole path: the name alone may be a repository's.
    components = {component_link(models_root, link) for link in links}
    for link in (models_root / ".selections").glob(COMPONENTS + "*"):
        if link not in components and not is_held(selected(link)):
            with models.freeing():
                unlink_selection(link)
    links = models.selection_links(models_root)
    linked = {selected(link) for link in links}
    # The files the collected assemblies link, in removed or not, then the assemblies
    # that remain, with the files they link and the names in those files' paths.
    deleted, replaced, remaining = set(), set(), []
    kept, known, used = set(), True, set()
    for assembly in _directories(resolved.glob("*")):
        if assembly not in linked and not is_held(assembly):
            if record := recorded(assembly):
                gone = deleted if assembly in removed else replaced
                gone.update(_hub_entries(record))
            with models.freeing():
                for snapshot, _ in pins(record) if record else ():
                    for ref in hub.pins_of(snapshot, assembly):
                        hub.unpin(ref)
                shutil.rmtree(assembly)
            continue
        remaining.append(assembly)
        # A damaged record protects no metadata: its assembly is rebuilt.
        try:
            paths, whole = _linked_paths(assembly)
        except models.ModelError:
            paths, whole = set(), False
        known = known and whole
        kept |= paths
        used.update(part for path in paths for part in path.parts)
    for entry in _directories(derived.glob("*")):
        if entry.name not in used:
            with models.freeing():
                shutil.rmtree(entry)
    for stage in _directories(models_root.glob(f"*/{models.LINK_STAGING}*")):
        with models.freeing():
            shutil.rmtree(stage)
    # A record that cannot be read may link any file: then none goes.
    if not known or not (deleted or replaced):
        return 0
    # Another models root may link the same files without a pin.
    elsewhere = _linked_elsewhere(models_root)
    if elsewhere is None:
        return 0
    kept |= elsewhere
    owners = {owner for path in (*links, *remaining) for owner in hub.pin_owners(path)}
    # What a removal asks for goes first (hub._holds_others).
    with models.freeing():
        freed = hub.release(deleted, kept, owners)
        return freed + hub.release(replaced, kept, owners, keep_shared=True)
    return 0


def _linked_elsewhere(models_root: Path):
    """The files that assemblies of this account's other models roots link; None where a
    root or a record cannot be read, as it may link any file."""
    roots = hub.known_models_roots()
    if roots is None:
        return None
    linked = set()
    for root in roots:
        with suppress(OSError):
            if os.path.samefile(root, models_root):
                continue
        try:
            entries = _directories(
                path
                for path in (root / ".resolved").iterdir()
                if not path.name.startswith(models.ENTRY_STAGING)
            )
        except (FileNotFoundError, NotADirectoryError):
            continue  # nothing installed there
        except OSError:
            return None
        for entry in entries:
            try:
                paths, whole = _linked_paths(entry)
            except models.ModelError:
                if entry.exists():
                    return None
                continue
            if not whole:
                return None
            linked |= paths
    return linked


def _linked_paths(assembly: Path):
    """The paths the record of assembly says it links, whatever else it holds, and
    whether those are all of them."""
    files = models.read_json(assembly / "model.json").get("files")
    if not isinstance(files, dict):
        return set(), False
    paths = [
        entry.get("path") if isinstance(entry, dict) else None
        for entry in files.values()
    ]
    return (
        {Path(path) for path in paths if isinstance(path, str)},
        all(isinstance(path, str) for path in paths),
    )


def _hub_entries(record):
    """The snapshot entries, not blobs, that record names; never a path that climbs out
    of its snapshot."""
    snapshots = set(_snapshots(record).values())
    return {
        Path(entry["path"])
        for entry in source_files(record)
        if hub.snapshot_of(entry["path"]) in snapshots
        and _stays_in_its_snapshot(entry["path"])
    }


def _stays_in_its_snapshot(path):
    """Whether path goes no higher than the Hub snapshot it names: a `..`
    before the snapshot is the cache's own, as where HF_HOME has one."""
    return ".." not in Path(path).absolute().relative_to(hub.snapshot_of(path)).parts


def _directories(paths):
    """The directories among paths, in name order: the entries and staging
    installations write, which are never links."""
    return sorted(p for p in paths if p.is_dir() and not p.is_symlink())
