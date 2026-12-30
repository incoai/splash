"""Install, without the Hub, the models its cache holds whole that Splash serves, as the
desktop app does when it launches."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Run as a script: import its siblings as the install package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "install"

from . import models, paths


def suggested():
    by_repository = {}
    for model, *_ in models.suggested():
        by_repository.setdefault(model.split(":")[0], []).append(model)
    return by_repository


def candidates(name, files, suggested_models):
    """The model IDs the repository's cached files may install as: one for
    each GGUF target held whole, else the repository itself."""
    from . import upstream

    def selects(model_id, target):
        """Whether model_id selects exactly target's files."""
        try:
            chosen = upstream.select_gguf(files, models.split_model_id(model_id)[1])
        except models.ModelError:
            return False
        return sorted(chosen[0]) == sorted(target.files)

    stem = name.split("/")[1].lower().removesuffix("-gguf")
    model = stem.split("-")
    targets = [(t, [f"{name}:{t.name}"]) for t in upstream.folder_targets(files)]
    for target in upstream.root_targets(files):
        words = target.name.split("-")
        shared = os.path.commonprefix([[w.lower() for w in words], model])
        variant = "-".join(words[max(len(shared), 1) :])
        aliases = [f"{name}:{variant}" if variant else name]
        if target.name.lower().startswith(stem + "."):
            # MODEL.Q4_K_M uses the same short ID as MODEL-Q4_K_M when unambiguous.
            aliases.insert(0, f"{name}:{target.name[len(stem) + 1 :]}")
        targets.append((target, aliases))
    ids = []
    for target, aliases in targets:
        for model_id in (*suggested_models.get(name, ()), *aliases):
            if selects(model_id, target):
                ids.append(model_id)
                break
    return ids or [name]


def present(link, **options):
    """Whether the files a start with options (assembly.reused) takes of the installation
    at link are on this Mac."""
    from . import assembly

    record = assembly.recorded(link)
    return record is not None and all(
        Path(entry["path"]).exists()
        for entry in assembly.reused(record, **options).values()
    )


def installed(repository, selection):
    """Whether selection's model is installed, at any commit, by its own ID or by another
    that links the GGUF files it names."""
    from . import assembly, hub, upstream

    if present(selection.link):
        return True
    try:
        names, _ = upstream.select_gguf(repository.files, selection.variant)
    except models.ModelError:
        return False  # no GGUF: its repository has one ID
    snapshot = hub.folder_name(repository.name) + "/snapshots/*/"
    for link in models.selection_links(selection.models_root):
        if link.parent.name == ".selections":
            continue  # of Text only or other options
        record = assembly.recorded(link)
        linked = [Path(e["path"]) for e in record["files"].values()] if record else []
        if all(any(path.match(snapshot + name) for path in linked) for name in names):
            if present(link):
                return True
    return False


def install_cached(models_root):
    """Install, without the Hub, each model the cache holds whole that is not
    installed in models_root."""
    from . import hub, upstream

    suggested_models = suggested()
    for name in hub.cached_repositories():
        try:
            repository = hub.Repository.resolve(name)
        except (models.ModelError, OSError):
            continue
        for model in candidates(name, repository.files, suggested_models):
            try:
                selection = models.Selection.of(models_root, model)
                if installed(repository, selection):
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    upstream.prepare(selection)
            except (models.ModelError, OSError):
                pass  # the installer refuses it


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", type=Path, default=paths.MODELS)
    parser.add_argument(
        "--records",
        action="store_true",
        help="only bring the installations' records up to date, which takes "
        "a second, and install nothing",
    )
    parser.add_argument(
        "--first", metavar="MODEL", help="the model whose record comes first"
    )
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from . import upstream

    with contextlib.redirect_stdout(io.StringIO()):
        upstream.bring_records_current(args.models, args.first)
    if not args.records:
        from . import hub

        hub.remove_abandoned_downloads()
        install_cached(args.models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
