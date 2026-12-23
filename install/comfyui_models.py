"""The files of image and video models that ComfyUI's loaders name: where those lie that are
here, and the download of those that are not. The plugin runs it with what a workflow's
loaders name, as JSON: {"missing": [FILE ...], "here": [FILE ...]}:

    python install/comfyui_models.py wanting NAMES
    python install/comfyui_models.py fetch NAMES
    python install/comfyui_models.py folders

They report in lines of JSON. The first, `wanting`, has what a download would take, to ask
the user, or null where Splash knows nothing of it; the last, `folders`, the folders for
ComfyUI's lists and the models in them, which is all that the launcher asks for; and where
it fails, `error` is the last. Between them fetch downloads, as
`splash generate` does: `part` says how much of it the next model takes, and `download` how
far that is.
"""

import argparse
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Run as a script, from the installation's install/ folder: import its
    # siblings as the install package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "install"

from . import paths

# The folder of ComfyUI's models that a file goes into, by its role in an assembly
# (generation_models.py).
KINDS = {
    "denoiser": "diffusion_models",
    "text_encoder": "text_encoders",
    "pixels": "vae",
    "fast_pixels": "vae",
    "audio": "vae",
    "distillation": "loras",
    "adapter": "loras",
    "preview": "vae_approx",
}
# What a workflow needs of a model, whatever else it takes in the place of Splash's.
CORE = "denoiser", "text_encoder", "pixels"


def kind(path):
    """The folder of ComfyUI's models for an assembly's file, or None for one that no loader
    names."""
    role = path.split("/")[0]
    return KINDS.get("adapter" if role.startswith("adapter_") else role)


def names(models_root):
    """The image and video models that ComfyUI's lists have by `folders`: those installed,
    and those of which the Hub cache has what a workflow needs."""
    from . import generation_models

    return sorted(
        {record["model"] for record in _records(models_root)}
        | {
            model.name
            for model in generation_models.MODELS
            if all(map(_cached, _core(model)))
        }
    )


def _core(model):
    return [model.files[f"{role}/model.safetensors"] for role in CORE]


def _cached(file):
    from . import diffusion

    return diffusion.cached(*file)


def _records(models_root):
    from . import assembly, models

    for link in models.selection_links(models_root):
        record = assembly.recorded(link)
        if record and not assembly.language_model(record):
            yield record


def folders(models_root):
    """The folders in which the files of these models lie, by the kind ComfyUI has for them:
    of those installed, and of any that the Hub cache has, whoever downloaded it."""
    from . import diffusion, generation_models

    files = [
        (path, Path(entry["path"]))
        for record in _records(models_root)
        for path, entry in record["files"].items()
    ]
    for model in generation_models.MODELS:
        for path, file in model.with_steps(*model.steps).files.items():
            if kind(path) and (entry := diffusion.cached(*file)):
                files.append((path, entry))
    found = {}
    for path, file in files:
        if (of := kind(path)) and os.path.exists(file):
            found.setdefault(of, set()).add(str(file.parent))
    return {of: sorted(places) for of, places in found.items()}


class Part:
    """What of one model a workflow lacks: files, (source, name) pairs in the model's order.
    coming: what the parts before it bring."""

    def __init__(self, model, files, coming, models_root):
        from . import models

        self.model, self.files = model, files
        self.selection = models.Selection.of(models_root, model.name)
        # The steps whose adapter, which is no part of the model by itself, it lacks.
        later = set(files) - set(model.files.values())
        self.steps = next(
            (a.steps for a in model.adapters if later & set(a.files.values())), None
        )
        # Whoever has another file in the place of one, or the same one elsewhere, is given
        # the others alone, and not the model with all that is there already.
        own = model.with_steps(*model.steps).files.values()
        self.whole = set(files) <= set(own) and all(
            file in files or file in coming or _cached(file) for file in _core(model)
        )

    def lacking(self):
        """The files that a download of it brings."""
        from . import diffusion

        if self.whole:
            return diffusion.lacking(self.selection, self.steps)
        return [file for file in self.files if not diffusion.cached(*file)]

    def fetch(self):
        from . import diffusion

        if self.whole:
            diffusion.prepare(self.selection, steps=self.steps)
        else:
            diffusion.fetch(self.model, self.files)


def parts(missing, here, models_root):
    """What Splash can bring of the files that a workflow lacks, by their names, beside those
    that are here; and the names of the others. The file of a denoiser says which model it
    is, as others, such as an autoencoder, have the same name in many repositories; its
    other files may be of either weights."""
    from . import generation_models

    named, left, found = {*missing, *here}, set(missing), []
    # Hugging Face may refuse a gated one, which is to be known before any other is fetched.
    for model in sorted(
        generation_models.MODELS, key=lambda each: not each.family.gated
    ):
        _, denoiser = model.files["denoiser/model.safetensors"]
        if Path(denoiser).name not in named:
            continue
        twins = [
            m for m in generation_models.MODELS if m.title == model.title and m != model
        ]
        files = {}
        for each in (model, *twins):
            for path, file in each.with_steps(*each.steps).files.items():
                name = Path(file[1]).name
                if kind(path) and name in left:
                    files.setdefault(name, file)
        if files:
            coming = [file for part in found for file in part.files]
            found.append(Part(model, [*files.values()], coming, models_root))
            left -= files.keys()
    return found, sorted(left)


def wanting(found, left):
    """What the user is asked before a download of these parts; None if there are none.
    left: the names of the files that it does not bring."""
    from . import diffusion

    if not found:
        return None
    files = [part.lacking() for part in found]
    terms = [diffusion.terms(part.model, some) for part, some in zip(found, files)]
    licenses = {}
    for each in terms:  # several models of one maker have the same
        license = licenses.setdefault(each["url"], {**each, "title": []})
        license["title"].append(each["title"])
    return {
        "title": ", ".join(dict.fromkeys(each["title"] for each in terms)),
        "bytes": diffusion.size({file for some in files for file in some}),
        "room": terms[0]["room"],
        "licenses": [
            {"title": ", ".join(each["title"]), "notice": each["notice"], "url": url}
            for url, each in licenses.items()
        ],
        "accept": [
            {"title": each["title"], "page": each["accept"]}
            for each in terms
            if each["accept"]
        ],
        "left": left,
    }


def _say(event, **more):
    print(json.dumps({"event": event} | more), flush=True)


def main(argv=None):
    from . import diffusion, hub, models

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", type=Path, default=paths.MODELS)
    does = parser.add_subparsers(dest="does", required=True)
    does.add_parser("folders")
    for name in ("wanting", "fetch"):
        does.add_parser(name).add_argument("names", type=json.loads)
    args = parser.parse_args(argv)
    try:
        models.take_stop_signals()
        if args.does != "folders":
            found, left = parts(args.names["missing"], args.names["here"], args.models)
            _say("wanting", download=wanting(found, left))
        if args.does == "fetch":
            hub.report_json_progress()
            for part in found:
                # What the app has downloaded meanwhile needs no request.
                if lacking := part.lacking():
                    _say("part", bytes=diffusion.size(lacking))
                    part.fetch()
        _say("folders", models=names(args.models), folders=folders(args.models))
    except (models.ModelError, OSError) as error:
        return models.failed(error)
    except models.Stopped as stop:
        return 128 + stop.number
    return 0


if __name__ == "__main__":
    # As models.py: the ModelError that is raised is then the one caught here.
    import importlib

    script = importlib.import_module("install.comfyui_models")
    importlib.import_module("install.models").leave(script.main())
