#!/usr/bin/env python3

"""Install and verify the model a Splash selection names.

Terms the installer modules share:
- selection: what `--model OWNER/REPO[:VARIANT]` and its source options name
  (Selection), or the local files a model is prepared from (local.py); its
  selection link, under the models root, points to what serves it.
- assembly: the directory an upstream model is served from, of links to
  source snapshot files and its record, model.json (assembly.py), built and
  published by upstream.py.
- source snapshot: a repository at one commit in the Hub cache, or local
  files: a draft directory, or what local.py prepares (hub.py).

This module holds what the installers share, and the command line.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

if __name__ == "__main__" and not __package__:
    # Run as a script by make, the launcher and `python install/models.py`:
    # import siblings as the install package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "install"

# The model ID syntax, which --model shares with the server, in modules of
# the standard library alone: the launcher imports this before .venv exists.
from server import serve_options

from . import paths

MODELS = paths.MODELS
# The bound on one JSON metadata file the installer reads, a larger one being
# refused unread: configs are kilobytes, and a shard index names every tensor,
# 14 MB for a checkpoint that stores each routed expert's tensors of its own
# (Model Optimizer's). The engine bounds the files it reads by its own rule.
MAX_JSON_BYTES = 64 * 1024 * 1024
# What installation_kind finds at a selection link: an assembly, or a Splash
# package an earlier release installed.
ASSEMBLY, PACKAGE = "assembly", "package"
# The --draft-model of an installation without a draft, whose cycles verify
# the host's chains alone (docs/models.md, Drafts): only a family that starts
# without one takes it (families.ModelFamily.gguf_drafts, Hy4-flash).
NO_DRAFT = "none"
# Splash packages, the prebuilt format that predated upstream loading, are no
# longer loaded: each package format names the MLX model of its family.
PACKAGE_REPLACEMENTS = {
    "splash-packed-q4": "mlx-community/Qwen3.8-27B-4bit",
    "splash-packed-q4-moe": "mlx-community/Qwen3.6-35B-A3B-4bit",
}
# Staging an interrupted installation leaves, which garbage collection
# removes: a selection link being replaced (beside the link), and an assembly
# or derived metadata entry being written (beside the published entries).
LINK_STAGING = ".prepare-"
ENTRY_STAGING = ".loading-"


class ModelError(RuntimeError):
    """A refusal or failure the installers report without a traceback;
    `kind` classes a Hub or network failure for the app
    (hub.failure_kind), or a disk without room ("disk"), None for any other;
    `details` are the numbers the app words that class by, which the error
    event carries beside it."""

    def __init__(self, message, kind=None, details=None):
        super().__init__(message)
        self.kind = kind
        self.details = details or {}


class EngineRefusal(ModelError):
    """The engine's refusal of the files or configuration a check gave it
    (run_engine), which it refuses again, not a failure to run the check:
    one it does not know, an I/O error, a crash."""


class VisionError(ModelError):
    """A refusal of the model's vision alone, which serving text only avoids:
    each caller names its own way to ask for that."""


def warn(message):
    """Report something the user may need to act on, on stderr."""
    print(f"Warning: {message}", file=sys.stderr, flush=True)


@contextmanager
def freeing():
    """Run a block that only frees space, removing what no installation
    uses: an OSError ends the block with a warning, and the caller goes on."""
    try:
        yield
    except OSError as error:
        warn(f"could not remove what no installation uses: {error}")


def run_engine(arguments, check):
    """The output of one of the engine's checks, `ENGINE ARGUMENTS`, which
    check names. A ModelError names an engine that cannot run, or that
    refuses the command line as one built before the check does, and what
    replaces it; else it gives the engine's refusal, its error: line without
    that prefix (an EngineRefusal, but for an I/O failure), or the whole
    report of an engine that ended before main() (dyld on an older macOS)."""
    engine = paths.BINARY
    replace = "reinstall Splash" if paths.PACKAGED else "rebuild it with make"
    try:
        result = subprocess.run(
            [str(engine), *arguments], capture_output=True, text=True
        )
    except OSError as error:
        raise ModelError(
            f"cannot run the engine {engine} ({error.strerror}); {replace}"
        ) from None
    if result.returncode == os.EX_USAGE:
        raise ModelError(f"the engine {engine} does not know this {check}; {replace}")
    if result.returncode:
        report = result.stderr.strip()
        refusals = [
            line.removeprefix("error: ")
            for line in report.splitlines()
            if line.startswith("error: ")
        ]
        if result.returncode in (os.EX_DATAERR, os.EX_SOFTWARE) and refusals:
            raise EngineRefusal(refusals[-1])
        raise ModelError(
            refusals[-1]
            if result.returncode > 0 and refusals
            else f"the engine's {check} failed: {report or f'status {result.returncode}'}"
        )
    return result.stdout


def is_hex_digest(value, length: int) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(rf"[0-9a-fA-F]{{{length}}}", value) is not None
    )


def is_safe_path(name) -> bool:
    """Whether name is a plain relative POSIX path: no absolute, empty, "."
    or ".." part, no backslash or control character, and none of the
    characters Hub download patterns read as globs (* ? [ ])."""
    if not isinstance(name, str):
        return False
    path = PurePosixPath(name)
    return (
        bool(path.parts)  # "" and "." have none
        and not path.is_absolute()
        and path.as_posix() == name
        and ".." not in path.parts
        and not any(character in name for character in "\\*?[]")
        and all(ord(character) >= 32 for character in name)
    )


def validate_repo_id(value: str) -> str:
    try:
        return serve_options.check_repo_id(value)
    except ValueError as error:
        raise ModelError(str(error)) from None


def split_model_id(value: str) -> tuple[str, str | None]:
    """owner/repo[:variant] -> (repository ID, variant or None)."""
    try:
        return serve_options.split_model_id(value)
    except ValueError as error:
        raise ModelError(str(error)) from None


def parse_draft_model(value: str) -> str:
    # NO_DRAFT installs the target without a draft. A local draft directory,
    # or a GGUF (Hy4-flash's DFly2 draft, or the Hy4-flash GGUF it borrows an
    # MTP block from), is recorded as an absolute path, so the installation
    # it selects does not depend on the working directory.
    if value == NO_DRAFT:
        return value
    if value and (local := Path(value).expanduser()).is_dir():
        return str(local.resolve())
    # A GGUF keeps its name, which a Hub cache's link to its blob holds.
    if value and is_gguf_file(local):
        return os.path.abspath(local)
    try:
        return validate_repo_id(value)
    except ModelError:
        raise argparse.ArgumentTypeError(
            "must be a local DFlash2 draft directory, a local DFly2 GGUF or "
            "Hy4-flash GGUF holding an MTP block, a Hugging Face repository ID "
            f"(owner/repo), or {NO_DRAFT} for no draft (Hy4-flash)"
        ) from None


def is_gguf_file(path) -> bool:
    """Whether path is a file named *.gguf, as the installer finds every GGUF
    by name (upstream.root_ggufs): a Hy4-flash --draft-model GGUF, its DFly2
    draft or the GGUF it borrows an MTP block from."""
    path = Path(path)
    return path.name.endswith(".gguf") and path.is_file()


def draft_selection(values):
    """What a selection keeps of the --draft-model values given, each as
    parse_draft_model returns it: None for none, the one, or a Hy4-flash
    model's two in name order, a tuple: its DFly2 draft and the Hy4-flash
    GGUF whose MTP block it borrows, which the installer tells apart by
    their content (upstream.split_draft_models), so either order names one
    installation. A ModelError refuses any other, before the target's family
    is known: a second value is a Hy4-flash model's alone, so one of the two
    must be a GGUF file on this Mac, the GGUF whose MTP block it borrows."""
    values = draft_models(values)
    if len(values) < 2:
        return values[0] if values else None
    if len(values) > 2 or len(set(values)) < 2:
        raise ModelError(
            "a model takes two drafts at most, each named once: a Hy4-flash "
            "model's DFly2 draft and the Hy4-flash GGUF whose MTP block it borrows"
        )
    if NO_DRAFT in values:
        raise ModelError(
            f"{NO_DRAFT} decodes without a draft, and stands alone: name it or a draft"
        )
    if not any(is_gguf_file(value) for value in values):
        raise ModelError(
            "a model takes one draft; --draft-model is repeatable for Hy4-flash "
            "alone, whose DFly2 draft is named beside the Hy4-flash GGUF on this "
            "Mac whose MTP block it borrows"
        )
    return tuple(sorted(values))


def draft_models(selected) -> tuple:
    """The --draft-model values of what a selection keeps of them
    (draft_selection), or of the values given: none, one, or a Hy4-flash
    model's two."""
    if selected is None:
        return ()
    return tuple(selected) if isinstance(selected, (list, tuple)) else (selected,)


def hash_file(path: Path, digest) -> str:
    """The hex digest of path's content fed to digest, a hashlib object."""
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256(path: Path) -> str:
    return hash_file(path, hashlib.sha256())


def read_json(path: Path):
    """The JSON object at path; a ModelError where it cannot be read, as
    where Python's JSON reader refuses it past its own bounds: an integer of
    more digits than it converts (ValueError), or arrays nested deeper than
    it recurses (RecursionError)."""
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            raise ModelError(f"JSON metadata is too large: {path}")
        value = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError) as error:
        raise ModelError(f"could not read {path}: {error}") from error
    if not isinstance(value, dict):
        raise ModelError(f"expected a JSON object in {path}")
    return value


def json_bytes(value) -> bytes:
    """Canonical JSON: the same value always encodes to the same bytes."""
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    ).encode()


def selection_link(
    models: Path,
    model_id: str,
    *,
    revision=None,
    language_only=False,
    draft_model=None,
    draft_revision=None,
) -> Path:
    """The selection link of model_id with these source options:
    OWNER/REPO[:VARIANT] under models for the model alone, else
    .selections/<hash of the selection>. A draft revision joins the hash only
    where one is given, so that every selection made before the option keeps
    its link."""
    repo_id, variant = split_model_id(model_id)
    if revision or language_only or draft_model or draft_revision:
        options = [model_id, revision, language_only, draft_model]
        return _hashed_link(
            models, options + ([draft_revision] if draft_revision else [])
        )
    if variant is None:
        return models / repo_id
    return models / f"{repo_id}{serve_options.VARIANT_SEPARATOR}{variant}"


def local_selection_link(
    models: Path, target, draft, mmproj, language_only, lora=None
) -> Path:
    """The selection link of a model prepared from local files (local.py):
    .selections/<hash of its paths and options>, apart from every Hub
    selection's, whose hashed form is a list. A selection without a LoRA
    adapter hashes as it did before selections had one."""
    if isinstance(draft, tuple):
        # A Hy4-flash model's two (draft_selection).
        draft = [str(named) for named in draft]
    selection = {
        "target": str(target),
        "draft": draft if isinstance(draft, list) else draft and str(draft),
        "mmproj": mmproj and str(mmproj),
        "language_only": language_only,
    }
    if lora:
        selection["lora"] = str(lora)
    return _hashed_link(models, selection)


def _hashed_link(models: Path, selection) -> Path:
    """.selections/<SHA-256 of selection's compact JSON> under models."""
    encoded = json.dumps(selection, separators=(",", ":"))
    return models / ".selections" / hashlib.sha256(encoded.encode()).hexdigest()


def selection_links(models: Path):
    """Every selection link under models, in the places selection_link names."""
    return [path for path in models.glob("*/*") if path.is_symlink()]


@dataclass(frozen=True)
class Selection:
    """What --model and its source options select, and its selection link."""

    model: str
    repo_id: str
    variant: str | None
    revision: str | None
    language_only: bool
    # What draft_selection keeps of the --draft-model values.
    draft_model: str | tuple[str, str] | None
    # The draft repository's branch, tag or commit, as revision is the
    # target's; None follows its default branch.
    draft_revision: str | None
    models_root: Path
    link: Path
    # The --max-context the model is to serve, None for auto, which the
    # installer holds to the family's most before any download
    # (upstream.refuse_context); it selects no other installation, and two
    # selections of one link are equal whatever theirs.
    max_context: int | None = field(default=None, compare=False)

    @classmethod
    def of(
        cls,
        models_root,
        model,
        *,
        revision=None,
        language_only=False,
        draft_model=None,
        draft_revision=None,
        max_context=None,
    ):
        repo_id, variant = split_model_id(model)
        models_root = Path(models_root).resolve()
        link = selection_link(
            models_root,
            model,
            revision=revision,
            language_only=language_only,
            draft_model=draft_model,
            draft_revision=draft_revision,
        )
        return cls(
            model,
            repo_id,
            variant,
            revision,
            language_only,
            draft_model,
            draft_revision,
            models_root,
            link,
            max_context,
        )


def installation_kind(link: Path):
    """What serves a selection link: an assembly (its model.json), a Splash
    package an earlier release installed (its manifest.json), or nothing
    (None)."""
    if (link / "model.json").exists():
        return ASSEMBLY
    if (link / "manifest.json").exists():
        return PACKAGE
    return None


def refuse_package(model, manifest, link=None):
    """Raise for a Splash package, whose manifest.json names a package format,
    with the MLX model to serve instead; another tool's manifest.json passes.
    For a package an earlier release installed at link, a link to its Hub
    snapshot, the message names the Hub cache folder holding its files, which
    nothing reads any more."""
    format_ = manifest.get("format") if isinstance(manifest, dict) else None
    name = format_.get("name") if isinstance(format_, dict) else None
    if name in PACKAGE_REPLACEMENTS:
        snapshot = link.resolve() if link is not None and link.is_symlink() else None
        files = ""
        if snapshot and snapshot.parent.name == "snapshots":
            folder = snapshot.parent.parent
            if folder.name.startswith("models--"):
                files = f" (its files in {folder} can be deleted)"
        raise ModelError(
            f"{model} is a Splash package, which Splash no longer loads{files}; "
            f"serve the MLX model of its family instead: splash serve --model "
            f"{PACKAGE_REPLACEMENTS[name]}"
        )


@contextmanager
def installation_lock(models: Path):
    """Exclusive access to everything written under models."""
    lock_path = models / ".install.lock"
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                "Another Splash model installation is running; waiting...",
                flush=True,
            )
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def link_selection(link: Path, target: Path):
    """Point the selection link at target, atomically. Only a link is ever
    replaced: a directory at its path is someone's own files."""
    if link.exists() and not link.is_symlink():
        raise ModelError(f"refusing to replace non-symlink model path: {link}")
    link.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(
        tempfile.mkdtemp(prefix=f"{LINK_STAGING}{link.name}-", dir=link.parent)
    )
    temporary = stage / "model"
    try:
        os.symlink(target, temporary, target_is_directory=True)
        os.replace(temporary, link)
    finally:
        temporary.unlink(missing_ok=True)
        stage.rmdir()


class Stopped(KeyboardInterrupt):
    """A stop signal, raised where it arrives, as Ctrl+C is, so that the
    folders an installer holds in `with` blocks are removed as it unwinds:
    an install SIGTERM ended left 11 MB in $TMPDIR."""

    def __init__(self, number):
        super().__init__(number)
        self.number = number


def raise_stopped(number, _frame):
    """The stop signals' handler (take_stop_signals). One stop ends the
    program; another, as one after a Ctrl+C the terminal sent to the launcher
    and its installer alike, must not cut short the unwinding it began."""
    for each in (signal.SIGINT, signal.SIGTERM):
        signal.signal(each, signal.SIG_IGN)
    raise Stopped(number)


def take_stop_signals():
    """Raise Stopped for SIGINT and SIGTERM from here on, both unblocked: the
    launcher starts an installer with them blocked, so that one sent while
    it starts is not lost; it arrives here. The launcher takes them so too."""
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, raise_stopped)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT, signal.SIGTERM))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Install Splash runtime weights")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument(
        "--model",
        type=serve_options.parse_model_id,
        help="Hugging Face repository ID (owner/repo[:variant]); prepare "
        "--loop-adapter alone takes none",
    )
    parser.add_argument("--revision", help="optional upstream branch, tag or commit")
    parser.add_argument(
        "--draft-model",
        type=parse_draft_model,
        action="append",
        help="the DFlash2 draft's repository or local directory, in place of the "
        "family's released one; for Hy4-flash, its DFly2 GGUF, the Hy4-flash "
        "GGUF a target without an MTP block borrows one from, or "
        f"{NO_DRAFT} to decode without a draft (repeatable for Hy4-flash, to "
        "name its DFly2 draft and that GGUF)",
    )
    parser.add_argument(
        "--draft-revision", help="optional draft repository branch, tag or commit"
    )
    parser.add_argument(
        "--language-only",
        action="store_true",
        help="skip vision preparation and loading",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    component = commands.add_parser(
        "component", help="fetch a PEFT LoRA or DFlash2 draft into the Hub cache"
    )
    component.add_argument("--kind", required=True, choices=("lora", "draft"))
    component.add_argument("--repo", required=True, metavar="OWNER/REPO[:LORA_FOLDER]")
    prepare = commands.add_parser("prepare")
    prepare.add_argument(
        "--json-progress",
        action="store_true",
        help="also report download progress as JSON lines on stdout",
    )
    prepare.add_argument(
        "--max-context",
        type=serve_options.parse_max_context,
        help="the context the model is to serve, which a model whose family "
        "serves less is refused for before any download",
    )
    prepare.add_argument(
        "--loop-adapter",
        type=serve_options.parse_loop_adapter,
        metavar="FOLDER",
        help="also fetch this loop adapter, a Hub repository's folder as "
        "OWNER/REPO:FOLDER, into the Hub cache, for starts without the Hub "
        "(--offline) to serve; one the cache holds is taken as it is, without "
        "the Hub, and a local folder as it is",
    )
    commands.add_parser("verify").add_argument("--full", action="store_true")
    commands.add_parser("link", help="print the selection link")
    commands.add_parser(
        "remove",
        help="remove the model's installations and the Hub cache files no other uses",
    )
    args = parser.parse_args(argv)
    if args.command == "component":
        if args.model is not None:
            parser.error("component takes --repo, not --model")
    elif args.model is None and getattr(args, "loop_adapter", None) is None:
        parser.error("the following arguments are required: --model")
    if args.model is None:
        # A component or loop adapter alone takes no target options.
        given = [
            option
            for option, value in (
                ("--revision", args.revision),
                ("--draft-model", args.draft_model),
                ("--draft-revision", args.draft_revision),
                ("--language-only", args.language_only),
            )
            if value
        ]
        if given:
            need = "needs" if len(given) == 1 else "need"
            parser.error(f"{' and '.join(given)} {need} --model")
    try:
        args.draft_model = draft_selection(args.draft_model)
    except ModelError as error:
        parser.error(f"argument --draft-model: {error}")
    if args.draft_revision is not None and local_draft(args.draft_model):
        parser.error(DRAFT_REVISION_OF_A_DIRECTORY)
    return args


# A local draft directory is files, not a repository with revisions.
DRAFT_REVISION_OF_A_DIRECTORY = (
    "--draft-revision cannot be used with a local --draft-model directory"
)


def local_draft(draft_model) -> bool:
    """Whether --draft-model names local files alone (parse_draft_model makes
    them absolute: a directory, or a Hy4-flash model's GGUFs), no Hub
    repository, of one value or of what draft_selection keeps of two."""
    drafts = [draft for draft in draft_models(draft_model) if draft != NO_DRAFT]
    return bool(drafts) and all(Path(draft).is_absolute() for draft in drafts)


def main(argv=None):
    args = parse_args(argv)
    # None for component or prepare --loop-adapter alone.
    selection = None
    if args.model is not None:
        selection = Selection.of(
            args.models,
            args.model,
            revision=args.revision,
            language_only=args.language_only,
            draft_model=args.draft_model,
            draft_revision=args.draft_revision,
            max_context=getattr(args, "max_context", None),
        )
    if args.command == "link":
        print(selection.link)
        return 0
    # The installers import this module, so it imports them once it exists.
    from . import assembly, hub, upstream

    try:
        take_stop_signals()
        if args.command == "component":
            from . import components

            hub.report_json_progress()
            path = components.fetch(args.kind, args.repo, args.models)
            print(
                json.dumps(
                    {
                        "event": "component",
                        "kind": args.kind,
                        "repo": args.repo,
                        "path": str(path),
                    }
                ),
                flush=True,
            )
        elif args.command == "prepare":
            if args.json_progress:
                hub.report_json_progress()
            if selection is not None:
                outcome = upstream.prepare(selection)
            if args.loop_adapter is not None:
                hub.loop_adapter_folder(args.loop_adapter, cached=True)
            if args.json_progress and selection is not None:
                # What it did, last, which the app words.
                print(json.dumps({"event": "prepared", "outcome": outcome}), flush=True)
        elif args.command == "remove":
            freed = upstream.remove(selection)
            print(json.dumps({"event": "removed", "bytes": freed}), flush=True)
        else:
            kind = installation_kind(selection.link)
            if kind == PACKAGE:
                refuse_package(
                    args.model,
                    read_json(selection.link / "manifest.json"),
                    selection.link,
                )
            if kind != ASSEMBLY:
                raise ModelError(f"{args.model} is not installed in {args.models}")
            assembly.verify(selection.link, full=args.full)
            print(
                f"Splash model {args.model} preflight passed "
                f"({'full' if args.full else 'quick'})."
            )
    except (ModelError, OSError) as error:
        if args.command in ("prepare", "remove", "component"):
            # The app and the launcher word the failure by it, beside any
            # progress and messages.
            # An OSError of the installer's own, as a disk that fills while
            # the model is put together, by the kind a download's has.
            kind, details = (
                (error.kind, error.details)
                if isinstance(error, ModelError)
                else (hub.failure_kind(error), {})
            )
            print(
                json.dumps(
                    {"event": "error", "kind": kind, **details, "message": str(error)}
                ),
                flush=True,
            )
        print(f"error: {error}", file=sys.stderr)
        return 1
    except Stopped as stop:
        # The status a shell gives a program the signal ends: 130 for
        # SIGINT, 143 for SIGTERM.
        return 128 + stop.number
    return 0


if __name__ == "__main__":
    # The other installer modules import this file by its module name. Run
    # that module, not this __main__ copy, so the ModelError they raise is the
    # one main() reports.
    import importlib

    installer = importlib.import_module("install.models")
    status = installer.main()
    if status in (128 + signal.SIGINT, 128 + signal.SIGTERM):
        # Interrupted, a download goes on in huggingface_hub's threads, which
        # the interpreter would wait for at exit (hub._interruptible): end
        # the process at once, its output written.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status)
    raise SystemExit(status)
