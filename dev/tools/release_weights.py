"""Check the weight images recorded by the hardware release jobs."""

import argparse
import difflib
import json
import re
from pathlib import Path


def parse_digests(data):
    """Validate a weight-digests record before indexing by component."""
    images = json.loads(data)
    if not isinstance(images, list) or not images:
        raise ValueError("expected a nonempty list of weight images")
    digests = {}
    for image in images:
        if not (
            isinstance(image, dict)
            and isinstance(image.get("component"), str)
            and image["component"]
            and image["component"] not in digests
            and type(image.get("bytes")) is int
            and image["bytes"] > 0
            and isinstance(image.get("sha256"), str)
            and re.fullmatch("[0-9a-f]{64}", image["sha256"])
        ):
            raise ValueError("invalid or repeated weight image")
        digests[image["component"]] = image["sha256"]
    return digests


def check(root, models, runners):
    """Compare even a failed gate's available records (runners = 0).
    For a successful gate require the full matrix of distinct runners."""
    artifacts = sorted(root.glob("runtime-release-*"))
    # The last two parts are the job index and SHA. The same runner used
    # for two jobs still counts only once.
    names = {path.name.rsplit("-", 2)[0] for path in artifacts}
    failed = False
    if runners and (runners < 2 or len(names) != runners or len(artifacts) != runners):
        print(
            f"expected {runners} distinct runners, found {len(names)} in {len(artifacts)} artifacts"
        )
        failed = True
    for model in models:
        folder = model.replace("/", "--").replace(":", "--")
        first = None
        compared = 0
        for artifact in artifacts:
            path = artifact / folder / "weights.json"
            if not runners and not path.exists():
                continue
            try:
                data = path.read_bytes().decode("utf-8")
                parse_digests(data)
            except (OSError, ValueError) as error:
                print(f"{path}: {error}")
                failed = True
                continue
            compared += 1
            if first is None:
                first, reference = path, data
            elif data != reference:
                print(f"{path} differs from {first}")
                print(
                    "".join(
                        difflib.unified_diff(
                            reference.splitlines(True), data.splitlines(True)
                        )
                    )
                )
                failed = True
        print(f"{model}: {compared} valid weight records")
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--runners", type=int, required=True)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    return 0 if check(args.root, args.models, args.runners) else 1


if __name__ == "__main__":
    raise SystemExit(main())
