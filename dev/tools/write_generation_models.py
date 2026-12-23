"""Write install/generation-models.json, the table of the image and video models that
the app reads, out of install/generation_models.py:

    .venv/bin/python dev/tools/write_generation_models.py

The table is also where the installer has the bytes of each file from, before it asks
the Hub for anything. Those stay as they are; of a file that is new to it, as at another
commit, Hugging Face is asked. dev/tests/install/test_diffusion.py holds it current.
"""

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from install import diffusion, generation_models


def written(sizes):
    """The table's text, with the bytes of each file, by its source and its name."""

    def listed(files):
        """Each file's bytes, by its name, by its REPOSITORY@COMMIT."""
        of = {}
        for source, name in files.values():
            of.setdefault(f"{source.repo}@{source.revision}", {})[name] = sizes[
                source, name
            ]
        return of

    table = [
        {
            "id": model.name,
            "title": model.title,
            "weights": "INT8" if model.quantized else "BF16",
            "video": model.video,
            "references": model.references,
            "family": model.family.name,
            "notice": model.family.notice,
            "license": model.license,
            "files": listed(model.files),
            # What only so many steps need, by their number.
            "later": {
                adapter.steps: listed(adapter.files)
                for adapter in model.adapters
                if adapter.path not in model.files
            },
        }
        for model in generation_models.MODELS
    ]
    return json.dumps(table, indent=1, ensure_ascii=False) + "\n"


def main():
    from huggingface_hub import HfApi

    sizes = dict(diffusion._sizes()) if diffusion.TABLE.exists() else {}
    new = {}
    for model in generation_models.MODELS:
        for source, name in model.with_steps(*model.steps).files.values():
            if (source, name) not in sizes:
                new.setdefault(source, set()).add(name)
    for source, names in new.items():
        found = HfApi().get_paths_info(
            source.repo, sorted(names), revision=source.revision
        )
        sizes |= {(source, file.path): file.size for file in found}
    diffusion.TABLE.write_text(written(sizes))


if __name__ == "__main__":
    main()
