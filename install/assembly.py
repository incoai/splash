"""Assemblies: the directories upstream models are run from.

An assembly is models/.resolved/<SHA-256 of its record>: links to its source
snapshots' files (hub.py) and to metadata derived from a GGUF
(models/.metadata/<key>), and model.json, the record naming its sources and
the identity of every linked file. It never changes once published.
Selection links point to assemblies; one that no selection links and nothing
holds is collected.

The paths a language model's assembly links, and what reads each (those of a
model `splash generate` runs are named in generation_models.py):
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
import shutil
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path

from . import families, gguf, hub, models

GGUF_VISION = "vision/mmproj.gguf"
LORA_FILES = ("adapter_config.json", "adapter_model.safetensors")
TARGET_FORMATS = ("mlx-affine", "gguf")
VISION_FORMATS = ("none", "safetensors", "gguf")
# What every record holds, and what a language model's adds (language_model).
RECORD_KEYS = {"version", "model", "family", "sources", "files"}
LANGUAGE_KEYS = {"target_format", "vision_format"}
# A text-only assembly of a family that serves images may record why the
# Hub's listing of its commit gave no tower Splash serves (vision_unavailable),
# so that later starts do not ask again until the commit moves
# (upstream._lacks_tower). One also records whether --weights auto loads any
# of its weights in another format than the default (quantizable_weights; null
# where the engine could not say), by which the app offers that option, and
# what its chat template makes of the reasoning efforts (reasoning, as
# /v1/models reports it; null where its tokenizer does not load), by which
# the app offers Thinking's choices; an assembly made before 1.7.4 does not.
OPTIONAL_RECORD_KEYS = {"vision_unavailable", "quantizable_weights", "reasoning"}
FILE_RECORD_KEYS = {"path", "bytes", "mtime_ns", "digest"}
# An earlier release also recorded each file's change time, which its
# records are read without (current_file_record).
FORMER_FILE_KEYS = {"ctime_ns"}


def build(models_root: Path, record, files, current=None) -> Path:
    """The assembly of record, whose files map each assembly path to its
    source file: current, the assembly a selection link names, where it
    verifies and records the same, as one an earlier release built of the
    same files does (_read), so that the same files keep their directory and
    model.json, which the persistent cache's namespace digests; else an
    existing one if it verifies, else built again."""
    if current is not None:
        kept = current.resolve()
        with suppress(models.ModelError, OSError):
            if verify(kept) == record:
                return kept
    encoded = models.json_bytes(record)

    def write(stage):
        for name, path in files.items():
            link = stage / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(path.absolute())
        _write_durably(stage / "model.json", encoded)

    destination = models_root / ".resolved" / hashlib.sha256(encoded).hexdigest()
    _reuse_or_write(destination, write, verify)
    return destination


def _reuse_or_write(destination, write, check):
    """Reuse the entry at destination if check passes; else write it with
    write(stage) into a staging folder beside it, published by one rename and
    checked again. Call it under the installation lock, which serializes the
    writers of every entry."""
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
    """What model.json records of a linked file: its path, size and
    modification time, which verify compares on every start, as the engine
    does of a weight file it holds (WeightSource::checkUnchanged), and its
    content digest, which verify(full=True) recomputes (_digest_of); not its
    change time, which also moves when only its attributes change (an
    extended attribute, a permission, another link). recorded, the record an
    earlier assembly keeps of the file, gives the digest without reading the
    file while it keeps the path, size and modification time recorded, as
    verify trusts them to."""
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
    """A Hub cache file's name in blobs/: the digest the Hub publishes for it,
    the Git blob SHA-1 of a small file (40 hex digits) or the SHA-256 of an
    LFS file (64). Any other file's SHA-256."""
    blob = path.resolve()
    if blob.parent.name == "blobs" and (
        models.is_hex_digest(blob.name, 40) or models.is_hex_digest(blob.name, 64)
    ):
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
    record = _read(assembly)
    if record is None:
        raise models.ModelError("invalid resolved model record")
    verify_files(assembly, record["files"], full=full)
    return record


def remove_damaged(link: Path):
    """Remove from the Hub cache each file the assembly at link links there
    that is no longer the one recorded, so that the installation made again
    of one that does not verify downloads it, or without the Hub is refused:
    a blob keeps its name whatever becomes of its content, and would be
    recorded as whole by it (_digest). A file is read only where its
    modification time alone changed."""
    record = recorded(link)
    if record is None:
        return
    linked = _hub_entries(record)
    for entry in record["files"].values():
        path = Path(entry["path"])
        if path not in linked:
            continue
        with suppress(FileNotFoundError):
            stat = path.stat()
            if stat.st_size == entry["bytes"] and (
                stat.st_mtime_ns == entry["mtime_ns"]
                or _digest_of(path, entry["digest"]) == entry["digest"]
            ):
                continue
            print(f"Removing the damaged {path}", flush=True)
            blob = path.resolve()
            (blob if blob.name == entry["digest"] else path).unlink()


def verify_files(assembly, files, *, full=False, previous=None):
    """Check the links a start uses. A derived assembly may accept retimed
    sources after hashing them, or reuse its last verification of exactly
    the same file and digest. Return the records checked for publication."""
    verified = {}
    for name, entry in files.items():
        path = assembly / name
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
    """The record in the assembly at assembly, each file's as this release
    records it (current_file_record); None unless it has the shape build
    writes."""
    record = models.read_json(assembly / "model.json")
    if not _well_formed(record):
        return None
    record["files"] = {
        name: current_file_record(entry) for name, entry in record["files"].items()
    }
    return record


def current_file_record(entry):
    """A file's record as this release writes it: one an earlier release
    wrote without what this one no longer records (FORMER_FILE_KEYS)."""
    return {key: value for key, value in entry.items() if key not in FORMER_FILE_KEYS}


def language_model(record):
    """Whether record is a language model's, which `splash serve` serves,
    rather than one's that `splash generate` runs (generation_models.py)."""
    return "target_format" in record


def _well_formed(record):
    sources = record.get("sources")
    files = record.get("files")
    whole = (
        _well_formed_language(record)
        if language_model(record)
        else set(record) == RECORD_KEYS
    )
    return (
        whole
        and type(record["version"]) is int
        and record["version"] == 1
        and isinstance(record["model"], str)
        and isinstance(record["family"], str)
        and isinstance(sources, dict)
        and "target" in sources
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
            and (
                models.is_hex_digest(entry["digest"], 40)
                or models.is_hex_digest(entry["digest"], 64)
            )
            for name, entry in files.items()
        )
    )


def _well_formed_language(record):
    """Whether record has a language model's keys, and its own of them are
    of the shape build writes."""
    gguf_target = record["target_format"] == "gguf"
    sources = record.get("sources")
    return (
        set(record) - OPTIONAL_RECORD_KEYS
        == RECORD_KEYS | LANGUAGE_KEYS | ({"metadata"} if gguf_target else set())
        and isinstance(record.get("vision_unavailable", ""), str)
        and isinstance(record.get("quantizable_weights"), bool | None)
        and isinstance(record.get("reasoning"), dict | None)
        and ("vision_unavailable" not in record or record["vision_format"] == "none")
        and record["target_format"] in TARGET_FORMATS
        and record["vision_format"] in VISION_FORMATS
        and (not gguf_target or models.is_hex_digest(record["metadata"], 64))
        and isinstance(sources, dict)
        and set(sources) - {"tokenizer"} == {"target", "draft"}
    )


def _source_files(record):
    """Local components never become Hub-owned just because they are in
    a subdirectory of a source's snapshot."""
    draft = record["sources"].get("draft")
    local_draft = draft is not None and draft["revision"] is None
    for name, entry in record["files"].items():
        if name.startswith("lora/") or (local_draft and name.startswith("draft/")):
            continue
        yield entry


def _snapshots(record):
    """(repository ID, commit) of each Hub source an assembly links files
    from -> the snapshot its files lie in. Each is found from a linked file's
    path, not the cache location: HF_HUB_CACHE may name another folder now
    than when the assembly was built."""
    sources = {
        (hub.folder_name(source["repo"]), source["revision"]): (
            source["repo"],
            source["revision"],
        )
        for source in record["sources"].values()
        if source["revision"] is not None
    }
    snapshots = {}
    for entry in _source_files(record):
        path = hub.snapshot_of(entry["path"])
        key = path and (path.parent.parent.name, path.name)
        if key in sources:
            snapshots[sources[key]] = path
    return snapshots


def pins(record):
    """The Hub snapshot of each source an assembly links files from
    (_snapshots), with its repository ID: the snapshots its installation
    pins."""
    return sorted((path, repo) for (repo, _), path in _snapshots(record).items())


def source(record, role):
    """An assembly's source, "target", "draft" or "tokenizer" (the release
    whose tokenizer serves a target that holds only a tiktoken one,
    upstream.borrowed_tokenizer), read without the Hub from
    what the assembly links: its local directory, or the snapshot its files
    lie in (_snapshots), however the Hub cache is configured now."""
    named = record["sources"][role]
    repo, revision = named["repo"], named["revision"]
    if revision is None:
        return hub.Repository.local_directory(repo)
    path = _snapshots(record).get((repo, revision))
    if path is None:
        raise models.ModelError(f"the installation links no file of {repo}@{revision}")
    return hub.Repository.cached(repo, revision, path)


def recorded(link: Path):
    """The record of the assembly a selection link names, whether or not the
    assembly still verifies; None without a record of the shape build
    writes."""
    try:
        return _read(link)
    except models.ModelError:
        return None


def matches_hub_model(record, model):
    """Compare Hub IDs, including the GGUF variant, without changing the
    installed spelling used in the record, source paths or cache identity."""
    return (
        record["sources"]["target"]["revision"] is not None
        and record["model"].lower() == model.lower()
    )


def family(path: Path):
    """The family the assembly path names was installed as, its record's
    (families.FAMILIES); None without a record of the shape build writes, or
    for a family this release does not serve."""
    record = recorded(path)
    return record and families.named(record["family"])


def vocabulary(path: Path) -> int:
    """The vocabulary the assembly path names serves: its DFlash2 draft's
    (draft/config.json), which the engine refuses unless it is its target's
    (ModelDescriptor.mm readDraftLayout)."""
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
    """The .metadata entry derived from these source file records. The same
    content at another path or time is the same source; the adapter
    (gguf.py) and the tokenizers library that writes tokenizer.json are part
    of the derivation."""
    from importlib.metadata import version

    identity = {
        "sources": [{"bytes": s["bytes"], "digest": s["digest"]} for s in sources],
        "adapter": models.sha256(Path(gguf.__file__)),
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
    """The key and the files, by assembly path, of the metadata derived from
    the GGUF files among files (assembly path -> source file): derived once,
    and again when its entry is damaged. records maps each source file to
    its record (file_record). Call it under the installation lock."""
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


@contextmanager
def claim(models_root: Path, paths):
    """Keep the Hub cache files at paths, there yet or not, from a removal or
    an update of another model while the block installs one that links them
    (Repository.cached_paths). They are the files of the record of a staging
    entry this holds (hold_locked), which collect_garbage keeps as it does an
    assembly's a server holds, and removes once nothing does, as when the
    installation was killed. Enter it before looking at which files are there."""
    entries = models_root / ".resolved"
    entries.mkdir(parents=True, exist_ok=True)
    with models.installation_lock(models_root):
        stage = Path(tempfile.mkdtemp(prefix=models.ENTRY_STAGING, dir=entries))
        files = {str(path): {"path": str(path)} for path in paths}
        (stage / "model.json").write_bytes(models.json_bytes({"files": files}))
        held = hold_locked(stage)
    with held:
        try:
            yield
        finally:
            with models.installation_lock(models_root):
                shutil.rmtree(stage)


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
    """The assembly path names, an assembly or a selection link to one, and
    what holds it: its model.json opened under a shared lock, which keeps
    the assembly from collect_garbage while open in this process or one that
    inherited it. path is read under the installation lock of the models
    root the assembly was built in, where collection runs, so the assembly
    is never neither linked nor held; the lock needs write access to that
    root. A ModelError refuses a path that names no assembly or cannot be
    held."""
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


def is_held(assembly: Path) -> bool:
    """Whether a server or a generation holds the assembly (hold), or an
    installation under way its claim."""
    try:
        with (assembly / "model.json").open("rb") as record:
            fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    return False


def collect_garbage(models_root: Path, *, removed=()) -> int:
    """Remove what no installation uses, and return the bytes this frees in
    the Hub cache: assemblies that no selection links and nothing holds,
    with the pins in their own name (upstream.publish) and the files of
    their Hub snapshots no remaining assembly links (hub.release); metadata
    entries the remaining assemblies do not link; and staging an
    interrupted installation left, but not the claim of one under way, whose
    files stay as an assembly's do (claim). Each is a directory
    (_directories): anything else there, such as the .DS_Store Finder leaves,
    is not an installation's. A remaining assembly whose record cannot be
    read links files no one can tell, so then no Hub cache file goes; nor does
    one an installation of another models root links, pinned or not, nor any
    while one of those cannot be read (_linked_elsewhere). Call it under the
    installation lock, where all of these are written. The assemblies in
    removed, which a removal unlinked, go as a deletion asks; any other
    goes as the update that replaced it leaves it, whichever collection
    finds it: a snapshot another tool may share stays whole (hub.release).
    It only frees space: a failure is a warning (models.freeing), and the
    rest goes on."""
    resolved, derived = models_root / ".resolved", models_root / ".metadata"
    links = models.selection_links(models_root)
    linked = {link.resolve() for link in links}
    # The Hub snapshot files the assemblies collected link: those in removed,
    # and the others'; the assemblies that remain, whose pins in their own
    # name are this root's as its links' are; the files these link, and
    # whether their records name them all; the metadata entries they link.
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
        used |= {
            path.relative_to(derived).parts[0]
            for path in paths
            if path.is_relative_to(derived)
        }
    for entry in _directories(derived.glob("*")):
        if entry.name not in used:
            with models.freeing():
                shutil.rmtree(entry)
    for stage in _directories(models_root.glob(f"*/{models.LINK_STAGING}*")):
        with models.freeing():
            shutil.rmtree(stage)
    if not known or not (deleted or replaced):
        return 0
    # Another models root may link the same files without a pin, as one an
    # earlier release installed or one of local files the Hub cache holds:
    # what the others link stays, and where one cannot be read, all of it.
    elsewhere = _linked_elsewhere(models_root)
    if elsewhere is None:
        return 0
    kept |= elsewhere
    owners = {owner for path in (*links, *remaining) for owner in hub.pin_owners(path)}
    # A failure to tell the files kept apart frees none of them. What a
    # removal asks for goes first, so that the files the others link are
    # told apart from another tool's by what is left (hub._holds_others).
    with models.freeing():
        freed = hub.release(deleted, kept, owners)
        return freed + hub.release(replaced, kept, owners, keep_shared=True)
    return 0


def _linked_elsewhere(models_root: Path):
    """The files the installations of the other models roots this account
    knows link (hub.known_models_roots), by their records' paths: every
    assembly's, whether a selection links it, something holds it or its
    root's next collection removes it, and those an installation under way
    there claims (claim); None where a root or a record of one cannot be
    read, or the roots cannot be told, as they may link any file. An assembly
    that goes while it is read links nothing."""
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
                if not path.name.startswith(models.ENTRY_STAGING) or is_held(path)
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
    """The files the record of the assembly at assembly says it links, by
    their paths as recorded, and whether those are all of them: not where it
    holds no files, or an entry that names no path, whose other entries'
    paths are returned all the same. The record is read as it stands,
    whatever else it holds, so that one this release would build again still
    says what it links; a ModelError where it cannot be read."""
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
    """The files an assembly links from its Hub sources' snapshots
    (_snapshots), as its record names them: the snapshots' entries, not the
    blobs they name. A local source's files are never among them, nor a path
    that climbs out of its snapshot, as a record is only a file on disk."""
    snapshots = set(_snapshots(record).values())
    return {
        Path(entry["path"])
        for entry in _source_files(record)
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
