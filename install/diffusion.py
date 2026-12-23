"""The installation of the models `splash generate` runs (generation_models.py).

It follows no branch: a model with the files that this release names starts without the
Hub. Its assembly (assembly.py) links them as they are, by the paths that
DiffusionModel.files has.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path

from . import assembly, generation_models, hub, models, upstream

# What the app reads of the models, and the bytes of their files, which are nowhere
# else: written by dev/tools/write_generation_models.py.
TABLE = Path(__file__).with_name("generation-models.json")


@cache
def _sizes():
    """The bytes of every file that the models are made of, by its source and its
    name (TABLE)."""
    return {
        (generation_models.Source(*source.split("@")), name): size
        for model in json.loads(TABLE.read_text())
        for files in (model["files"], *model["later"].values())
        for source, named in files.items()
        for name, size in named.items()
    }


def cached(source, name):
    """Where the Hub cache has this file of a model, at whichever commit another
    tool may have downloaded it, or None."""
    entries = (
        hub.snapshot(source.repo, commit) / name
        for commit in hub.cached_snapshots(source.repo)
    )
    size = _sizes()[source, name]
    return next((entry for entry in entries if hub.size_of(entry) == size), None)


def wanting(selection, steps=None):
    """What installing the model selection names would download, with the files that
    so many steps need, to ask the user before it: without a request, and without a
    change to anything here. `accept` is the page where Hugging Face has to be told
    first that the license is accepted, if it asks for that."""
    return terms(generation_models.named(selection.model), lacking(selection, steps))


def lacking(selection, steps=None):
    """The files that installing the model selection names would download, with those
    that so many steps need: (source, name) pairs in the model's order, each once."""
    files = generation_models.named(selection.model).with_steps(steps).files
    record = assembly.recorded(selection.link) or {"files": {}}
    return [
        *dict.fromkeys(
            file
            for path, file in files.items()
            if not _links(record, {path: file}) and not cached(*file)
        )
    ]


def size(files):
    """The bytes of these files of the models', (source, name) pairs."""
    return sum(_sizes()[file] for file in files)


def terms(model, files):
    """What wanting says, of these files of the model's."""
    target = model.sources["target"]
    gated = model.family.gated and any(source == target for source, _ in files)
    return {
        "title": model.title,
        "bytes": size(files),
        "room": hub.room(),
        "notice": model.family.notice,
        "url": model.license,
        "accept": f"https://huggingface.co/{target.repo}" if gated else None,
    }


def installed(selection, steps=None):
    """Whether the model selection names is installed as this release names its
    files, with those that so many steps need, and they are all here: `splash
    generate` then downloads nothing for it."""
    model = generation_models.named(selection.model)
    record = assembly.recorded(selection.link)
    return (
        record is not None
        and _links(record, model.with_steps(steps).files)
        # Nor any that an earlier release named.
        and record["files"].keys() <= model.with_steps(*model.steps).files.keys()
    )


def prepare(selection, progress=None, steps=None):
    """Install the model selection names, with the files that so many steps
    need, unless it is installed, and return which it did (upstream.prepare).
    progress, if any, is the stream that gets the download's as JSON lines
    (hub.report_json_progress)."""
    model = generation_models.named(selection.model)
    if installed(selection, steps) and upstream._retain_installed(selection) is None:
        return upstream.UP_TO_DATE
    # `build/splash generate` refuses a GPU it does not know only once it has
    # the model: the check refuses it before a download. It takes 0.12 s, which
    # the starts of an installed model are spared.
    models.run_engine(["device-check", "generate"], "device check")
    if progress is not None:
        hub.report_json_progress(progress)
    try:
        with hub.as_model_errors(f"cannot install {model.name}"):
            assembly.remove_damaged(selection.link)
            _install(selection, model, steps)
    except models.ModelError as error:
        if installed(selection, steps) or not installed(selection):
            raise
        why = (
            f"no connection to the Hub ({error})" if error.kind == "offline" else error
        )
        ready = " or ".join(str(n) for n in model.steps if installed(selection, n))
        raise models.ModelError(
            f"{model.name} lacks what {steps} steps need, and cannot download it: "
            f"{why}. {ready} steps need nothing more",
            error.kind,
            error.details,
        ) from error
    return upstream.UPDATED


def _links(record, files):
    """Whether record, an installation's, links files (DiffusionModel.files) as
    they are named now, not as an earlier release named them, and they are
    here."""
    linked = record["files"]
    return all(
        path in linked
        and linked[path]["path"].endswith(
            f"/{hub.folder_name(source.repo)}/snapshots/{source.revision}/{name}"
        )
        and os.path.exists(linked[path]["path"])
        for path, (source, name) in files.items()
    )


def _install(selection, model, steps):
    """Install model with the files that so many steps need, beside those of
    other steps that its installation has. Where it is installed but for these,
    they alone are asked for and downloaded."""
    record = assembly.recorded(selection.link) or {"files": {}}
    had = [a.steps for a in model.adapters if _links(record, a.files)]
    files = model.with_steps(steps, *had).files
    here = {}
    if installed(selection):
        here = {
            path: Path(record["files"][path]["path"])
            for path, file in files.items()
            if _links(record, {path: file})
        }
    fetched = {path: file for path, file in files.items() if path not in here}
    repositories, names = _resolved(fetched.values(), selection.link)
    claimed = [
        *(path for link in here.values() for path in (link, link.resolve())),
        *(
            path
            for source, repository in repositories.items()
            for path in repository.cached_paths(names[source])
        ),
    ]
    later = [
        f" for {adapter.steps} steps, with {adapter.title}, which has the model's "
        "license"
        for adapter in model.adapters
        if adapter.path in fetched and adapter.path not in model.files
    ]
    with assembly.claim(selection.models_root, claimed):
        what = f"Installing {model.name}{''.join(later)}"
        downloaded = _download(model, what, repositories, names)
        whole = replace(model, files=files)
        upstream.publish(
            selection.models_root,
            selection.link,
            {
                "version": 1,
                "model": model.name,
                "family": model.family.name,
                "sources": {
                    role: asdict(source) for role, source in whole.sources.items()
                },
            },
            here
            | {
                path: downloaded[source][name]
                for path, (source, name) in fetched.items()
            },
        )


def fetch(model, files):
    """Download these of the model's files, (source, name) pairs, into the Hub cache:
    for ComfyUI, which has others in the place of the rest. Nothing is installed."""
    with hub.as_model_errors(f"cannot download files of {model.name}"):
        _download(model, f"Downloading files of {model.name}", *_resolved(files))


def _resolved(files, installation=None):
    """The repositories of these files, (source, name) pairs, by their sources, and the
    names of each. A repository of two roles is asked once."""
    names, repositories, offline = {}, {}, None
    for source, name in files:
        names.setdefault(source, []).append(name)
    for source in names:
        repository = hub.Repository.resolve(
            source.repo,
            source.revision,
            installation=installation,
            unreachable=offline,
            unreachable_kind="offline",
        )
        # Without a connection, only the first waits for the Hub.
        if repository.unreachable_kind == "offline":
            offline = repository.unreachable_reason
        repositories[source] = repository
    return repositories, names


def _download(model, what, repositories, names):
    """Each source's names -> their local paths, downloaded where the Hub cache
    lacks them, once the user is told for what, how much that is, and of the
    license."""
    for source, repository in repositories.items():
        for name in names[source]:
            listed, _ = repository.sizes.get(name, (None, None))
            if listed not in (None, _sizes()[source, name]):
                # It would be taken for one that is not here (cached), for ever.
                raise models.ModelError(
                    f"{name} of {source.repo} has {listed} bytes, and not those that "
                    f"install/{TABLE.name} has for it"
                )
    stored, missing = (
        {
            source: sum(size for size, _ in sizes(repository, names[source]))
            for source, repository in repositories.items()
        }
        for sizes in (hub.Repository.stored, hub.Repository.missing)
    )
    whole, following = sum(stored.values()), sum(missing.values())
    amount = f"{upstream.gigabytes(following)} to download"
    if not following:
        amount = "all its files are downloaded already"
    print(
        f"{what}: {amount}. {model.family.notice}: {model.license}",
        flush=True,
    )
    if following:
        # The room for all is made sure of ahead of the first, which another
        # one's partial files would still take: a download removes its own alone.
        hub.remove_abandoned_downloads()
    downloaded = {}
    for source, repository in repositories.items():
        # The first download makes sure of the room for those that follow, and
        # all report as one, the model's.
        following -= missing[source]
        downloaded[source] = repository.download(
            names[source],
            reserve=following,
            within=(
                model.sources["target"].repo,
                whole - stored[source] - following,
                whole,
            ),
        )
    return downloaded
