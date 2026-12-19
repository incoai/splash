"""Prepare a model for the server from files already on this Mac.

prepare_local_model is the installer's public interface, for applications
that download models themselves and start the server on what it prepares,
with Splash's own Python and this checkout or release on PYTHONPATH:

    from install.local import ModelError, prepare_local_model

    model = prepare_local_model(
        "/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf",
        draft="/models/Qwen3.8-27B-DFlash2",
        mmproj="/models/Qwen3.8-27B-GGUF/mmproj-BF16.gguf",
    )

and then `python -m server.server MODEL --model OWNER/REPO --binary ENGINE`,
ENGINE being the engine of the same checkout or release (build/splash, or
engine/splash in a release). It checks the files with the rules the
installer and the engine hold a download to, and it makes no network
request.

Stability: prepare_local_model and ModelError keep their names, parameters,
defaults, results and errors across the releases of one major version; a
release may add keyword parameters whose defaults keep that behavior.
Nothing else under install/ is public, nor is the layout of the directory
prepared, which is for the server and the engine of the release that
prepared it: after an upgrade, prepare it again, as `splash serve` does at
every start, at little cost.
"""

from __future__ import annotations

import functools
import json
import os
import socket
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # The desktop app invokes the same helper by script path under -I.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "install"

from . import assembly, families, hub, models, paths, upstream
from .models import ModelError

__all__ = ["ModelError", "prepare_local_model"]


def prepare_local_model(
    target,
    draft=None,
    *,
    mmproj=None,
    lora=None,
    language_only=False,
    models_dir=paths.MODELS,
    max_context=None,
):
    """Prepare the target and its DFlash2 draft for the server, and return
    the directory the server loads, an absolute pathlib.Path.

    target: a GGUF file, any part of a split GGUF naming all of them, which
    lie beside it; or a directory whose root holds an MLX model (config.json,
    tokenizer files and a safetensors checkpoint) or else GGUF targets of
    one name, the name's whole file before its split parts, beside any
    vision projector named mmproj.
    draft: the directory of a DFlash2 draft (config.json and safetensors
    weights) trained for the target's family; Hy4-flash's DFly2 GGUF file
    (dev/tools/hy4_dfly_gguf.py); for a Hy4-flash GGUF without an MTP block,
    another Hy4-flash GGUF that holds one, a file or any part of a split
    GGUF, whose block the target then drafts with, or a pair of the two;
    or, for Hy4-flash, "none" (models.NO_DRAFT) to decode without one, as
    it does without a draft named; any other family refuses "none"
    (upstream.refuse_draft_selection).
    Without one, the draft released for the family is taken from the Hugging
    Face cache (HF_HUB_CACHE), at the commit last recorded there for its
    default branch, as `hf download REPO` and `splash serve` record it; where
    the cache lacks it, a draft the family named before that the cache holds
    (Qwen4-35B-A3B's RadixArk/Qwen4-35B-A3B-Dflash2), which a printed line
    names.
    mmproj: a GGUF target's vision projector, a GGUF file, with which it
    serves images; a GGUF target serves text only without one, as one of a
    family without a vision tower (Flint) always does. An MLX target's
    vision tower is in its checkpoint, and it serves images unless
    language_only, or unless the engine refuses its tower and its family
    serves text instead (Inkling-2-Mini), which a printed line says.
    lora: the directory of a PEFT LoRA adapter trained for the target
    (adapter_config.json and adapter_model.safetensors), which the engine
    applies to the target's projections as it runs, the quantized weights
    unchanged. For the modules it accepts and their ranks and scales, see
    docs/models.md, LoRA adapters.
    language_only: serve text only.
    models_dir: where prepared models are kept, Splash's own models
    directory by default. Preparations there run one at a time, beside the
    installations `splash serve` makes.

    The directory links the files and never changes. Preparing the same
    files again returns it again, reading only their metadata, sizes and
    modification times, and a vision tower's weights, which the engine
    prepares each time (under a second); the first preparation reads each
    file outside the Hugging Face cache once, for its digest. Once a file
    changes, or a download moves the draft's default branch, preparing again
    returns another directory: serve that one. The server holds the directory
    it serves until it exits, and takes models_dir's installation lock to hold
    it when it starts, so it needs write access there; a directory a later
    preparation no longer returns is removed only once no server holds it,
    with the files of its Hub snapshots no other installation links, unless
    another tool shares the snapshot.

    A ModelError, "cannot prepare TARGET: REASON", refuses the files Splash
    cannot serve without a download (a missing file, an unsupported format,
    a draft of another model), naming any file of them but the target in
    its reason; an OSError is a failure of the file system.
    """
    target = _path(target)
    try:
        return _prepare_paths(
            target, draft, mmproj, lora, language_only, models_dir, max_context
        )
    except ModelError as error:
        raise type(error)(f"cannot prepare {target}: {error}") from None


def _prepare_paths(
    target, draft, mmproj, lora, language_only, models_dir, max_context=None
):
    """prepare_local_model of an absolute target, whose ModelError gives the
    reason alone."""
    draft = models.draft_selection(
        [
            named if named == models.NO_DRAFT else _path(named)
            for named in models.draft_models(draft)
        ]
    )
    mmproj = None if mmproj is None else _path(mmproj)
    lora = None if lora is None else _path(lora)
    models_root = Path(models_dir).expanduser().resolve()
    return _prepare(
        target, draft, mmproj, lora, language_only, models_root, max_context
    )


def _prepare(target, draft, mmproj, lora, language_only, models_root, max_context=None):
    """prepare_local_model, of its paths made absolute."""
    if mmproj and language_only:
        raise ModelError(
            f"{mmproj} is a vision projector, which a model that serves text "
            "only (language_only) does not load"
        )
    for named in models.draft_models(draft):
        if named != models.NO_DRAFT and not named.is_dir() and not named.is_file():
            raise _not_a_draft_directory(named)
    if mmproj and not mmproj.is_file():
        raise ModelError(
            f"mmproj {mmproj} is not a file: a vision projector is a GGUF file"
        )
    adapter = _lora_files(lora) if lora else {}
    link = models.local_selection_link(
        models_root, target, draft, mmproj, language_only, lora
    )
    with tempfile.TemporaryDirectory(prefix="splash-target-") as scratch:
        source, inspected = _inspect(target, mmproj, language_only, Path(scratch))
        inspected = _prepared_tower(target, mmproj, source, inspected, Path(scratch))
        upstream.refuse_context(inspected.family, max_context)
        tokenizer, files = None, {}
        if inspected.tokenizer is not None:
            tokenizer, files = upstream.borrowed_tokenizer(
                source, inspected.tokenizer, lambda: _release(inspected.tokenizer)
            )
        # The draft, apart from the GGUF a Hy4-flash target borrows its MTP
        # block from.
        selected = draft
        draft, _ = upstream.split_draft_models(inspected.family, selected)
        # A GGUF file is a draft only of a family whose drafts are GGUFs
        # (split_draft_models refuses one for any other).
        if (
            draft
            and draft != models.NO_DRAFT
            and draft.is_file()
            and not (inspected.family.gguf_drafts and models.is_gguf_file(draft))
        ):
            raise _not_a_draft_directory(draft)
        if upstream.uses_hy4_mtp(inspected.family, inspected.config, selected):
            repo = upstream.HY4_MTP
        else:
            repo = _draft(inspected.family, draft)
        if not isinstance(repo, upstream.NoDraft):
            files |= upstream.draft_files(repo, inspected)
        files |= upstream.mtp_files(inspected, selected, Path(scratch))
    files |= {path: source.paths[name] for path, name in inspected.files.items()}
    files |= adapter
    record = upstream.assembly_record(
        str(target), inspected, source, repo, tokenizer=tokenizer
    )
    return upstream.publish(models_root, link, record, files)


def _prepared_tower(target, mmproj, source, inspected, scratch):
    """inspected once the engine prepared its tower from source's files: a
    GGUF's mmproj, named, is refused where it cannot (upstream.check_vision);
    an MLX target of a family that serves text instead serves text
    (upstream.prepared_tower)."""
    try:
        if mmproj:
            upstream.check_vision(inspected, source.paths, scratch)
            return inspected
        checked = upstream.prepared_tower(
            inspected,
            source.paths,
            scratch,
            lambda: upstream.mlx_target(source, True, scratch),
        )
    except models.VisionError as error:
        fix = "omit mmproj" if mmproj else "pass language_only=True"
        raise models.VisionError(f"{error}; {fix} to serve text only") from None
    if checked is not inspected:
        print(f"{target} serves text only: {checked.vision_note}.", flush=True)
    return checked


def _not_a_draft_directory(draft):
    return ModelError(
        f"draft {draft} is not a directory: a DFlash2 draft is the directory "
        "of its config.json and safetensors weights (Hy4-flash's DFly2, a "
        "GGUF file)"
    )


def _lora_files(lora):
    """The assembly's files of the PEFT LoRA adapter in the directory lora
    (assembly.LORA_FILES), which the engine checks as it loads them."""
    files = {"lora/" + name: lora / name for name in assembly.LORA_FILES}
    missing = [path.name for path in files.values() if not path.is_file()]
    if missing:
        raise ModelError(
            f"lora {lora} is not a PEFT LoRA adapter's directory: it holds no "
            + " and no ".join(missing)
        )
    return files


def _from_installation(args):
    """Serve the exact installed target with this start's local components.

    Keep its tokenizer (including borrowed files), target shards and chosen
    vision projector. Do not re-select a target from a cache that might now
    contain different variants, or fall back to a draft the user replaced.
    """
    root = args.models.resolve()
    link = Path(args.target)
    resolved = link.resolve(strict=True)
    record = assembly.recorded(resolved)
    if (
        not record
        or not assembly.matches_hub_model(record, args.installed)
        or resolved.parent != root / ".resolved"
    ):
        raise ModelError(f"{link} is not an installation of {args.installed}")
    selected = {
        name: entry
        for name, entry in record["files"].items()
        if not (args.language_only and name.startswith("vision/"))
        and not (args.draft_model and name.startswith("draft/"))
        and not name.startswith("lora/")
    }
    component = upstream.component_link(root, link)
    previous = assembly.recorded(component)
    # Only target shards always came from the verified base. A local draft
    # can name the very same path as an installed draft without checking it.
    cached = {}
    if previous and previous["sources"]["target"] == record["sources"]["target"]:
        cached = {n: e for n, e in previous["files"].items() if n.startswith("target/")}
    checked = assembly.verify_files(resolved, selected, previous=cached)
    files = {name: Path(entry["path"]) for name, entry in selected.items()}
    if args.language_only:
        record["vision_format"] = "none"
    if args.lora:
        files.update(_lora_files(_path(args.lora)))
    family = families.named(record["family"])
    if family is None:
        raise ModelError(f"unknown installed family {record['family']}")
    upstream.refuse_context(family, getattr(args, "max_context", None))
    if args.draft_model:
        # A Hy4-flash model's DFly2 draft is a GGUF file (Repository.local_draft);
        # the MTP block it borrows comes with its installation alone.
        draft, donor = upstream.split_draft_models(
            family, models.draft_selection(args.draft_model)
        )
        if donor is not None or draft is None:
            raise ModelError(
                f"{donor or args.draft_model[0]} lends an MTP block, which an "
                "installed model borrows only from its own selection: install "
                "it with that --draft-model, or serve the files with --model-dir"
            )
        draft = hub.Repository.local_draft(draft)
        # model-check reads only headers, also from the installed shards.
        target = upstream.Target(
            record["target_format"],
            record["vision_format"],
            resolved / "config.json",
            resolved / "target",
            family,
            {},
        )
        files.update(upstream.draft_files(draft, target))
        record["sources"]["draft"] = draft.identity()

    def handoff(held):
        with socket.socket(fileno=args.handoff) as sender:
            socket.send_fds(sender, [b"H"], [held.fileno()])

    return upstream.publish(
        root,
        component,
        record,
        files,
        base=(link, resolved, checked),
        handoff=handoff if args.handoff is not None else None,
    )


def _path(value) -> Path:
    """value as an absolute path whose parent is resolved: a file's own name
    stays, as a Hub cache file's link to its blob does."""
    path = Path(os.path.abspath(Path(value).expanduser()))
    return path.parent.resolve() / path.name


def _inspect(target, mmproj, language_only, scratch):
    """target's files (hub.Repository) and the target upstream finds in
    them, its configuration and headers written into scratch."""
    if target.is_dir():
        repo = hub.Repository.local_directory(target)
        # The files at its root are the target's: a safetensors file in a
        # subdirectory, a draft's say, makes no MLX model.
        if any("/" not in n and n.endswith(".safetensors") for n in repo.files):
            if mmproj:
                raise ModelError(
                    f"{mmproj} is a GGUF target's vision projector; an MLX "
                    "target keeps its vision tower in its checkpoint"
                )
            try:
                inspected = upstream.with_text_fallback(
                    lambda text_only: upstream.mlx_target(repo, text_only, scratch),
                    language_only,
                )
            except models.VisionError as error:
                raise models.VisionError(
                    f"{error}; pass language_only=True to serve text only"
                ) from None
            if inspected.vision_note:
                print(
                    f"{target} serves text only: {inspected.vision_note}.", flush=True
                )
            return repo, inspected
        directory, names = target, _gguf_in(repo.files)
    elif target.is_file():
        if not target.name.endswith(".gguf"):
            raise ModelError(
                "it is not a GGUF file; a target is a GGUF file or a model directory"
            )
        directory, names = target.parent, upstream.split_parts(target)
    else:
        raise ModelError("it does not exist")
    files = {name: directory / name for name in names}
    projector = None
    if mmproj:
        if mmproj.name in files:
            raise ModelError(f"{mmproj} is named as one of the target's files")
        files[mmproj.name] = mmproj
        projector = functools.partial(_projector, mmproj)
    repo = hub.Repository.local_files(str(target), files)
    try:
        inspected = upstream.gguf_target(repo, names, scratch, projector=projector)
    except models.VisionError as error:
        raise models.VisionError(f"{error}; omit mmproj to serve text only") from None
    if mmproj and not inspected.family.vision:
        raise ModelError(
            f"{mmproj} is a vision projector, which a {inspected.family.name} "
            "model, without a vision tower, does not load"
        )
    return repo, inspected


def _gguf_in(files):
    """The files of the GGUF target at the root of a directory of files that
    the root targets' one name selects (upstream.named_target), in split
    order, whatever vision projectors (named mmproj) lie beside it."""
    targets = upstream.root_targets(files)
    if not targets:
        raise ModelError(
            "it holds no model at its root: no safetensors checkpoint, and no "
            "GGUF file but vision projectors (named mmproj)"
        )
    target = upstream.named_target(targets, {found.name for found in targets})
    if target is None:
        listed = ", ".join(map(str, targets))
        raise ModelError(
            f"it holds several GGUF targets ({listed}); pass the target's file"
        )
    return upstream.target_files(target)


def _projector(mmproj, repo, family):
    """mmproj's name and header in repo, if it is a vision projector Splash
    loads for family's tower (upstream.read_projector, upstream.projector_fit);
    a refusal names mmproj."""
    try:
        header, precision, kind = upstream.read_projector(repo, mmproj.name)
    except ModelError as error:
        raise models.VisionError(f"{mmproj}: {error}") from None
    loads, description = upstream.projector_fit(header, precision, kind, family)
    if not loads:
        raise models.VisionError(
            f"{mmproj} ({description}) is not a vision projector Splash loads "
            f"for {family.name}, a {upstream.wanted_projector(family)}"
        )
    return mmproj.name, header


def _release(release):
    """The repository of release (families.TokenizerRelease), whose tokenizer
    serves a target that holds only its tiktoken tokenizer, at its commit,
    from the Hugging Face cache, with no request to the Hub: its snapshot must
    hold the tokenizer files (upstream.release_tokenizer)."""
    compat = upstream.TOKENIZER_COMPAT
    try:
        source = hub.Repository.resolve(
            release.repo,
            release.revision,
            unreachable="preparing local files asks no Hub",
        )
        upstream.release_tokenizer(source)
    except ModelError as error:
        raise ModelError(
            f"it holds only a tiktoken tokenizer, which Splash does not load, and "
            f"its tokenizer is {release.repo}'s {compat}: {error}; run 'hf download "
            f'{release.repo} --revision {release.revision} --include "{compat}*"\''
        ) from None
    return source


def _draft(family, draft):
    """The draft's files: the directory draft, or else, without one, the
    draft released for family at the commit the Hugging Face cache records
    for its default branch, or where the cache lacks it or holds it in part
    a draft the family named before that it holds (upstream.family_draft),
    with no request to the Hub (hub.Repository.resolve). "none", and a
    family no draft is released for without one, install none
    (upstream.NO_DRAFT), for a family that starts without one
    (upstream.split_draft_models refuses them first for any other); a DFly2
    GGUF file is the draft's one file (hub.Repository.local_draft)."""
    if draft == models.NO_DRAFT or (not draft and family.draft_repo is None):
        return upstream.NO_DRAFT
    if draft:
        return hub.Repository.local_draft(draft)
    # Splash ships no hf command: Hugging Face's own package installs it.
    download = (
        f"run 'hf download {family.draft_repo}' "
        "(hf comes with 'pip install -U huggingface_hub')"
    )
    try:
        return upstream.family_draft(
            family,
            lambda name: hub.Repository.resolve(
                name,
                unreachable="no draft was given, and preparing local files asks no Hub",
            ),
            f"{download} to draft with it",
        )
    except ModelError as error:
        raise ModelError(
            f"{error}; {download}, or pass a local {family.name} DFlash2 draft "
            "directory with --draft-model on the command line or draft= in Python"
        ) from None


def _main(argv=None):
    """The launcher's helper, run by Splash's Python after setup. Its stdout
    is only prepare_local_model's result, or as it exits 1 its refusal, a
    serve record failure the launcher reports, of the reason alone, without
    the target the launcher was given. Preparation messages use stderr."""
    import argparse

    from server import serve_options, serve_record

    parser = argparse.ArgumentParser(description="Prepare local Splash model files")
    parser.add_argument("target")
    parser.add_argument("--installed", metavar="MODEL")
    parser.add_argument("--handoff", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--models", type=Path, default=paths.MODELS)
    parser.add_argument("--draft-model", action="append")
    parser.add_argument("--mmproj")
    parser.add_argument("--lora")
    parser.add_argument("--language-only", action="store_true")
    parser.add_argument("--max-context", type=serve_options.parse_max_context)
    args = parser.parse_args(argv)
    try:
        models.take_stop_signals()
        with redirect_stdout(sys.stderr):
            if args.installed:
                prepared = _from_installation(args)
            else:
                prepared = _prepare_paths(
                    _path(args.target),
                    models.draft_selection(args.draft_model),
                    args.mmproj,
                    args.lora,
                    args.language_only,
                    args.models,
                    args.max_context,
                )
        print(prepared)
    except ModelError as error:
        print(json.dumps(serve_record.failure(serve_record.MODEL, str(error))))
        return 1
    except OSError as error:
        print(json.dumps(serve_record.failure(serve_record.INTERNAL, str(error))))
        return 1
    except models.Stopped as stop:
        return 128 + stop.number
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
