"""MiniMax-H3-Image, an image model: assemblies of target format h3-image.

Splash installs it from MiniMax's release (families.H3_IMAGE: release), one
variant per installation (H3_IMAGE.variants): `MiniMaxAI/MiniMax-H3-Image:int8-6`,
its six steps with a head each. Its weights are converted into the engine's
images (image_recipe.py, recipe RECIPE) as they are read from the release at
the commit H3_IMAGE.revisions pins, by range requests of its safetensors
files, none of which is downloaded (conversion.py). The images are a derived
entry, .converted/<key> (assembly.converted), keyed by the content IDs of
the files read (INPUTS), the recipe's identity (recipe_identity), the DiT
and its QKFIX blocks. The text encoder is the video family's: the same
repository at the same commit, packaged the same way (video.encoder_package),
so an installation of both shares its entry .converted/<package key>.

The paths an assembly links:
  weights/dit-<dit>/     the DiT's images: FastH3's int8 blocks and QKFIX
                         blocks, prep and io (fasth3.py's layout), the
                         per-step output heads (heads.safetensors), the
                         adaLN tables of the image timesteps
                         (adaln.safetensors) and manifest.json
  weights/vae/           the image VAE's decoder (image_vae_dec.bin and
                         manifest_image_dec.json)
  tokenizer/, LICENSE    the release's tokenizer, which the server encodes
                         prompts with, and its license
  NOTICE                 the license's notice (H3_IMAGE.notice), which the
                         conversion writes: the release has no NOTICE file
  encoder/               the text encoder's package, as video.py links it

Its record's sources are the release and the encoder; `image` adds the
variants, the entry's key and the encoder's package. prepare_local takes a
directory of images converted before (dit-<dit>/, vae/, tokenizer/ and
LICENSE) and links its files as they are.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

from . import assembly, conversion, hub, models, upstream, video
from .families import H3_IMAGE

# The recipe's name, in its derived entry's key with its numerics' revision
# and the video recipes' (recipe_identity): its units call fasth3.py's block,
# prep and time-embedding functions, whose numerics video.REVISION names.
RECIPE = "h3-image-w8a8-v1"
REVISION = 1
# The release's files the conversion reads (inputs), besides the
# transformer's shards that INDEX lists.
TRANSFORMER = "transformer/"
INDEX = TRANSFORMER + "model.safetensors.index.json"
CONFIG = TRANSFORMER + "config.json"
HEADS = "pdd_fused_heads.safetensors"
PDD_CONFIG = "pdd_config.json"
SCHEDULER = "scheduler/scheduler_config.json"
VAE = "vae/diffusion_pytorch_model.safetensors"
VAE_CONFIG = "vae/config.json"
INPUTS = (INDEX, CONFIG, HEADS, PDD_CONFIG, SCHEDULER, VAE, VAE_CONFIG)
# The image VAE decoder's directory in an entry, the files the engine reads
# there, and the notice the conversion writes.
VAE_DIR = "vae"
VAE_FILES = ("image_vae_dec.bin", "manifest_image_dec.json")
NOTICE = "NOTICE"


def recipe_identity():
    """The recipe's identity in its derived entry's key (conversion.key)."""
    return f"{RECIPE}+r{REVISION}+video-r{video.REVISION}"


def is_source(files):
    """Whether a repository's files are MiniMax's release of MiniMax-H3-Image."""
    return H3_IMAGE.release_index in files and INDEX in files


def is_local(path: Path):
    """Whether a local directory holds MiniMax-H3-Image: images converted
    before, or MiniMax's release, which is refused."""
    return (path / H3_IMAGE.release_index).is_file() or _is_converted(path)


def _is_converted(path: Path):
    images = all((path / name).is_dir() for name in (VAE_DIR, "tokenizer"))
    return images and bool(variants(path))


def variants(path: Path):
    """The variants whose DiT a directory of images holds."""
    return [n for n, v in H3_IMAGE.variants.items() if (path / f"dit-{v.dit}").is_dir()]


def installed(model_root: Path):
    """The variants the assembly at model_root serves, name -> ImageVariant."""
    return {n: H3_IMAGE.variants[n] for n in variants(model_root / "weights")}


def inputs(release):
    """The files the conversion reads, REPO/NAME -> the content ID the Hub
    reports; release as the Hub listed it."""
    wanted = list(INPUTS)
    wanted += [
        n
        for n in release.files
        if n.startswith(TRANSFORMER) and n.endswith(".safetensors")
    ]
    if missing := sorted(n for n in wanted if n not in release.sizes):
        raise models.ModelError(
            f"{release.name} is missing files MiniMax-H3-Image needs: {', '.join(missing)}"
        )
    return {f"{release.name}/{n}": release.sizes[n][1] for n in sorted(wanted)}


def entry_key(release, variant):
    """The derived entry of variant converted from release: its inputs, the
    recipe's identity, the DiT, its QKFIX blocks, and the notice the
    conversion writes into the entry."""
    return conversion.key(
        inputs(release),
        recipe_identity(),
        variant.dit,
        {"qkfix": list(variant.qkfix), "notice": H3_IMAGE.notice},
    )


def units(stage, name, variant, release):
    """The units converting the variant's entry (image_recipe.units),
    imported as they are asked for: image_recipe needs numpy, which the
    launcher's environment lacks."""
    from . import image_recipe

    return image_recipe.units(stage, name, variant, release)


def _variant(selection, installed):
    """The variant selection names: a model ID without one keeps the
    variant the installation at its link holds, or else takes
    H3_IMAGE.default_variant."""
    if selection.spec:
        raise models.ModelError(
            f"{selection.model} is an image model: it takes no spec"
        )
    held = (installed or {}).get("image", {}).get("variants")
    name = selection.variant or (held or [H3_IMAGE.default_variant])[0]
    if name not in H3_IMAGE.variants:
        raise models.ModelError(
            f"{selection.repo_id} has no variant {name}: its variants are "
            + ", ".join(H3_IMAGE.variants)
        )
    return name, H3_IMAGE.variants[name]


def _refuse_options(model, *options):
    """An image model takes none of a language model's source options."""
    if any(options):
        raise models.ModelError(
            f"{model} is an image model: it takes no DFlash2 draft, vision "
            "projector or language-only option"
        )


def recorded_packages(models_root: Path, *records):
    """The encoder packages assemblies record, by the encoder's (repo,
    revision): those of records, then of the assemblies under models_root,
    image installations' and video installations' alike (video.py's
    recorded_packages reads video installations' only)."""
    resolved = models_root / ".resolved"
    found = [*records]
    if resolved.is_dir():
        found += [assembly.recorded(entry) for entry in sorted(resolved.iterdir())]
    packages = {}
    for record in found:
        if not isinstance(record, dict):
            continue
        for kind in ("image", "video"):
            held = record.get(kind)
            source = record.get("sources", {}).get("encoder")
            if (
                isinstance(held, dict)
                and isinstance(source, dict)
                and "encoder" in held
            ):
                identity = (source.get("repo"), source.get("revision"))
                packages.setdefault(identity, held["encoder"])
    return packages


def _release_files(repo):
    """The release's files an assembly links, by their assembly paths: its
    tokenizer/ and the license files."""
    files = {n: n for n in repo.files if n.startswith("tokenizer/")}
    if not files or "LICENSE" not in repo.files:
        raise models.ModelError(
            f"{repo.name} is missing files MiniMax-H3-Image needs: tokenizer/, LICENSE"
        )
    return files | {n: n for n in H3_IMAGE.license_files if n in repo.files}


def _source(name, link, installed, target):
    """A source at the commit H3_IMAGE.revisions pins, as video._source
    resolves the video family's: one Hub request when the Hub answered for
    target, or without one, the commit the installation records, which
    stands in for a pin only when it is the pin's, or the Hub cache's
    snapshot."""
    recorded = None
    if installed:
        sources = [*installed["sources"].values()]
        sources += installed["image"].get("sources", {}).values()
        recorded = next((s["revision"] for s in sources if s["repo"] == name), None)
    commit = H3_IMAGE.revisions.get(name)
    stands_in = recorded if commit in (None, recorded) else None
    asked = commit and target.files and not target.unreachable_reason
    try:
        return hub.Repository.resolve(
            name,
            commit,
            installation=link,
            installed=None if asked else stands_in,
            unreachable=target.unreachable_reason,
            unreachable_kind=target.unreachable_kind,
        )
    except models.ModelError as error:
        if not (asked and stands_in):
            raise
        return hub.Repository(
            name,
            commit,
            frozenset(),
            unreachable_reason=str(error),
            unreachable_kind=error.kind,
        )


def _files_of(directory: Path):
    """Each file in directory, links followed, by its name."""
    return {p.name: p for p in sorted(directory.iterdir()) if p.is_file()}


def images(directory: Path, dits):
    """The engine's images under directory, an entry or images converted
    before, by their names: each DiT's (dit-<dit>/, with its manifest,
    adaLN tables and heads) and the VAE decoder's (vae/), which must all be
    there."""
    files = {}
    for name in [f"dit-{d}" for d in dits] + [VAE_DIR]:
        found = _files_of(directory / name) if (directory / name).is_dir() else {}
        required = (
            (H3_IMAGE.dit_manifest, H3_IMAGE.adaln, H3_IMAGE.heads)
            if name.startswith("dit-")
            else VAE_FILES
        )
        found |= {n: found.get(n) for n in required}
        if missing := [n for n, p in found.items() if p is None]:
            raise models.ModelError(
                f"{directory} is missing files MiniMax-H3-Image needs: "
                + ", ".join(f"{name}/{n}" for n in missing)
            )
        files |= {f"{name}/{n}": p for n, p in found.items()}
    return files


def _assembly_path(name):
    """The assembly path of an image, license file or tokenizer file."""
    if name in (*H3_IMAGE.license_files, NOTICE) or name.startswith("tokenizer/"):
        return name
    return f"weights/{name}"


def _links(files, encoder):
    """The assembly's files (assembly path -> source file): the images under
    weights/, the tokenizer and license files as they are, the encoder's."""
    links = {_assembly_path(name): path for name, path in files.items()}
    links |= {f"encoder/{name}": path for name, path in encoder.items()}
    missing = sorted(name for name, path in links.items() if not path.is_file())
    if missing:
        raise models.ModelError("missing files: " + ", ".join(missing))
    return links


def _derived(root, key, stage):
    """The assembly's files of the entry key (assembly.converted)."""
    entry = assembly.converted(root, key, stage)
    return {_assembly_path(name): path for name, path in entry.items()}


def _record(model, target, encoder, variants, converted=None):
    return {
        "version": 1,
        "model": model,
        "family": H3_IMAGE.name,
        "target_format": H3_IMAGE.target_format,
        "vision_format": "none",
        "sources": {"target": target, "encoder": encoder.identity()},
        "image": {"variants": list(variants)} | (converted or {}),
    }


def prepare(selection, target, installed):
    """Install selection's MiniMax-H3-Image variant from target, MiniMax's
    release as this start resolved it, at its pinned commit unless the
    selection names a revision, with the text encoder at its pinned commit,
    as video.prepare installs a video variant: the images converted once
    into their entry, unless it is there, and published with the release's
    and the encoder's files in the assembly at the selection link; and
    return what it did (upstream.UPDATED and the other outcomes). A
    ModelError refuses what cannot be installed."""
    _refuse_options(
        selection.model,
        selection.draft_model,
        selection.draft_revision,
        selection.language_only,
    )
    name, variant = _variant(selection, installed)
    with hub.as_model_errors(f"cannot install {selection.model}"):
        if target.files and not is_source(target.files):
            raise models.ModelError(
                f"{selection.model} is not MiniMax's release of MiniMax-H3-Image: "
                f"serve {H3_IMAGE.release}:{H3_IMAGE.default_variant}"
            )
        if (
            not selection.revision
            and target.revision != H3_IMAGE.revisions[H3_IMAGE.release]
        ):
            target = _source(H3_IMAGE.release, selection.link, installed, target)
        why = target.unreachable_reason
        encoder = _source(H3_IMAGE.encoder, selection.link, installed, target)
        answered = all(
            repo.files and not repo.unreachable_reason for repo in (target, encoder)
        )
        if target.sizes:
            key = entry_key(target, variant)
        elif key := installed and installed["image"].get("key"):
            pass  # without the Hub, the verified installation's entry
        else:
            raise models.ModelError(f"cannot list {H3_IMAGE.release} on the Hub: {why}")
        target = video._listed(target)
        encoder = video._listed(encoder)
        package = video.encoder_package(
            encoder, recorded_packages(selection.models_root, installed)
        )
        names = _release_files(target)
        print(H3_IMAGE.license, flush=True)
        downloaded = target.download(names)
        files = _links(
            {path: downloaded[n] for n, path in names.items()},
            encoder.download(package.downloads),
        )
        root = selection.models_root
        previous = installed and selection.link.resolve()
        with contextlib.ExitStack() as held:
            stage = None
            if not assembly.is_converted(root, key):
                stage = held.enter_context(assembly.converting(root, key))
                # Another installation may have published it meanwhile.
                if not assembly.is_converted(root, key):
                    _convert(stage, name, variant, target, selection.model)
            encoder_stage = video._encoder_entry(held, root, package, selection.model)
            converted = {"key": key, "encoder": package.record(), "sources": {}}
            record = _record(
                selection.model, target.identity(), encoder, [name], converted
            )
            published = upstream.publish(
                root,
                selection.link,
                record,
                files,
                derive=lambda: (
                    _derived(root, key, stage)
                    | video._encoder_derived(root, package, encoder_stage)
                ),
            )
    print(
        f"Splash model {selection.model} is installed in {selection.link}", flush=True
    )
    if not answered:
        return upstream.UNREACHABLE
    return upstream.UP_TO_DATE if published == previous else upstream.UPDATED


def _convert(stage, name, variant, release, model):
    """Convert the variant's images into the staging folder stage, from the
    release at its commit, resuming what an interrupted conversion wrote."""
    print(
        f"Converting {model} into the engine's images as it reads MiniMax's "
        "release (about 69 GB); an interrupted conversion resumes.",
        flush=True,
    )
    conversion.convert(stage, units(stage, name, variant, release), model)


def prepare_local(
    target: Path, models_root: Path, link: Path, draft, mmproj, language_only
):
    """prepare_local_model of MiniMax-H3-Image in the directory target, of
    images converted before, every variant it holds; the text encoder comes
    from the Hugging Face cache at its pinned commit, as video.prepare_local
    takes it. MiniMax's release is refused. No network request."""
    _refuse_options(str(target), draft, mmproj, language_only)
    if not _is_converted(target):
        raise models.ModelError(
            f"{target} is MiniMax's release of MiniMax-H3-Image, which Splash "
            f"converts as it installs it: serve {H3_IMAGE.release}:{H3_IMAGE.default_variant}"
        )
    held = variants(target)
    files = images(target, [H3_IMAGE.variants[v].dit for v in held])
    files |= {
        n: target / n
        for n in (*H3_IMAGE.license_files, NOTICE)
        if (target / n).is_file()
    }
    files |= {f"tokenizer/{n}": p for n, p in _files_of(target / "tokenizer").items()}
    encoder = hub.Repository.resolve(
        H3_IMAGE.encoder,
        H3_IMAGE.revisions[H3_IMAGE.encoder],
        unreachable="preparing local files asks no Hub",
    )
    package = video.encoder_package(encoder, recorded_packages(models_root))
    encoder_files = encoder.download(package.downloads)
    print(H3_IMAGE.license, flush=True)
    record = _record(
        str(target),
        {"repo": str(target), "revision": None},
        encoder,
        held,
        {"encoder": package.record()},
    )
    with contextlib.ExitStack() as stack:
        stage = video._encoder_entry(stack, models_root, package, str(target))
        return upstream.publish(
            models_root,
            link,
            record,
            _links(files, encoder_files),
            derive=lambda: video._encoder_derived(models_root, package, stage),
        )
