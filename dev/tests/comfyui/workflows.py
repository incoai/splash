"""Runs the example workflows with Splash's own engine, and compares the noise levels and output
heads that it gets with those by which `splash generate` makes the same in as many steps.

    LISTENING_TO=ENGINE COMFYUI/.venv/bin/python dev/tests/comfyui/workflows.py COMFYUI [--small] [--keep=FOLDER] [WORDS ...]

The files come from the Hub cache; what is not there is passed over. --small: pictures and
videos of few pixels.
"""

import dataclasses
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import comfyui_workflows as workflows  # noqa: E402


def files(speed, folder):
    """Puts the files that a workflow names where ComfyUI looks for them; those that are missing."""
    for kind, source, file in speed.needed:
        found = speed.cached(source, file)
        if not found:
            yield file
            continue
        to = folder / kind / Path(file).name
        to.parent.mkdir(exist_ok=True)
        if not to.exists():
            to.symlink_to(os.path.realpath(found))


def heads(speed):
    count = len(speed.levels) - 1
    stated = not (speed.adapter or speed.model.levels or speed.model.schedule)
    return [
        [1.0] + [float(k == step) for k in range(1, count)] if stated else [1.0]
        for step in range(count)
    ]


def check(speed, steps, size):
    """What a step got, against the table. `size`: of the picture that was made."""
    if speed.levels_at:
        speed = dataclasses.replace(speed, levels=speed.levels_at(size))
    assert len(steps) == len(speed.levels) - 1, f"{len(steps)} steps"
    apart = [abs(s["sigma"] - level) for s, level in zip(steps, speed.levels)]
    if speed.model.video:
        apart += [abs(s["sound_sigma"] - x) for s, x in zip(steps, speed.sound)]
    for step, wanted in zip(steps, heads(speed), strict=True):
        given = step.get("heads", [1.0])
        assert len(given) == len(wanted), given
        apart += [abs(a - b) for a, b in zip(given, wanted, strict=True)]
    return max(apart)


def main(comfyui, *words):
    small, keep = (
        "--small" in words,
        next((w[7:] for w in words if w.startswith("--keep=")), None),
    )
    words = [w for w in words if not w.startswith("--")]
    chosen = [s for s in workflows.speeds(print) if all(w in s.title for w in words)]
    chosen = [s for s in chosen if s.title in words] or chosen
    sys.path.insert(0, str(HERE))
    import server

    server.use(comfyui)
    bad = 0
    with tempfile.TemporaryDirectory(prefix="splash-models-") as models:
        missing = {s.title: list(files(s, Path(models))) for s in chosen}
        flags = ["--use-pytorch-cross-attention"]
        comfy = server.ComfyUI(
            comfyui,
            models,
            gpu=True,
            flags=flags,
            SPLASH_ENGINE=str(HERE / "listening"),
        )
        # ComfyUI refuses a link that leads out of its folder.
        shutil.copy(Path(comfyui) / "input/example.png", comfy.base / "input")
        try:
            info = server.ask("/object_info")
            for speed in chosen:
                if missing[speed.title]:
                    print(
                        f"{speed.title}: not run, {missing[speed.title][0]} is not here"
                    )
                    continue
                nodes = workflows.graph(speed)
                opened = json.loads(
                    (workflows.FOLDER / f"{speed.title}.json").read_text()
                )
                assert opened == workflows.page(nodes, info, speed), (
                    "its file is another workflow"
                )
                if small:
                    for each in nodes.values():
                        for name, least in (
                            ("width", 512),
                            ("height", 320),
                            ("length", 22),
                        ):
                            # Not where it is a picture's own, or another node says it.
                            size = each["inputs"].get(name)
                            if size and not isinstance(size, list):
                                each["inputs"][name] = least
                comfy.new_lines(), comfy.new_log()
                began = time.time()
                done = comfy.run(nodes)
                took = time.time() - began
                if done["status"]["status_str"] != "success":
                    print(f"WRONG {speed.title}: {done['status']['messages'][-1]}")
                    bad += 1
                    continue
                steps = [x for x in comfy.new_lines() if x.get("do") == "step"]
                slow = [x for x in comfy.new_log().splitlines() if "more slowly" in x]
                given = Image.open(comfy.base / "input/example.png").size
                # A model whose levels go by the size has it from a node of its own, --small or not.
                size = given if speed.more == workflows.EDIT else workflows.SIZE
                apart = check(speed, steps, size)
                wrong = bool(slow) or apart > 1e-6
                bad += wrong
                print(
                    f"{'WRONG ' if wrong else ''}{speed.title}: {took:.1f} s, levels and heads {apart:.0e} apart"
                    f"{', ' + slow[0] if slow else ''}",
                    flush=True,
                )
                for output in done["outputs"].values() if keep else ():
                    for file in [
                        f for v in output.values() if isinstance(v, list) for f in v
                    ]:
                        if isinstance(file, dict) and "filename" in file:
                            made = (
                                comfy.base
                                / "output"
                                / file["subfolder"]
                                / file["filename"]
                            )
                            (Path(keep) / f"{speed.title}{made.suffix}").write_bytes(
                                made.read_bytes()
                            )
        finally:
            comfy.end()
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(*sys.argv[1:])
