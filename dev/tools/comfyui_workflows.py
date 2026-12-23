"""Writes the example workflows, one for each thing that a model of Splash's makes, out of the table
by which its app and `splash generate` choose LoRAs, strengths and noise levels, and a card for
each, which ComfyUI's list of templates shows. A workflow opens as one block with what one sets,
and has all else inside of it, a subgraph.

    COMFYUI/.venv/bin/python dev/tools/comfyui_workflows.py COMFYUI

Only the three loaders are this plugin's; all else is ComfyUI's own nodes. dev/tests/comfyui/workflows.py
runs them.
"""

import dataclasses
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Where ComfyUI looks for a plugin's templates.
FOLDER = ROOT / "comfyui/comfyui-splash/example_workflows"
SHIFTS = (12.0, 3.0)  # of MiniMax-H3's video and sound, unless a node sets others
SIZE, FRAMES = (1024, 1024), 124
PICTURE = (
    'A hand-painted cafe sign on weathered white wood that reads "OPEN TILL LATE" in thick black capitals, '
    "a brass chain, warm evening light, photograph with shallow depth of field."
)
VIDEO = (
    "integrated_multimodal_description: [Shot 1] A red fox trots from left to right through fresh snow at dawn, "
    "its breath steaming in the cold air; the camera tracks beside it at eye level. Sound: soft crunching steps "
    "in snow, a light wind."
)
CHANGE = (
    "Make it a snowy winter night, lit by a lantern, and keep everything else as it is."
)


# How a workflow's name ends for a number of steps other than the model's own, which has no end.
# There are none for the rest, so that few are to choose from. ComfyUI's page opens a template by
# its name in an address, so it has no spaces.
ENDS = {"MiniMax-H3-Video": {2: "-Fast"}}
# What the standard one also comes for, as the end of a name.
EDIT, FRAMES_GIVEN = "-Edit", "-from-First-and-Last-Frame"
MORE = {
    "MiniMax-H3-Video": (FRAMES_GIVEN,),
    "Qwen-Image-2.1-Turbo": (EDIT,),
    "Ideogram-4.6": (EDIT,),
}
# What the cards say of the models, by the names of their workflows: a name, in lines, and what it makes.
MAKES = {
    "MiniMax-H3-Video-from-Pictures": ("MiniMax-H3", "Video from pictures"),
    "MiniMax-H3-Video-from-First-and-Last-Frame": (
        "MiniMax-H3",
        "Video from its first\nand last frame",
    ),
    "MiniMax-H3-Video": ("MiniMax-H3", "Video with sound"),
    "MiniMax-H3-Image": ("MiniMax-H3\nImage", "Picture"),
    "Qwen-Image-2.1-Turbo": ("Qwen-Image\n2.1 Turbo", "Picture"),
    "Z-Image-Turbo": ("Z-Image\nTurbo", "Picture"),
    "Ideogram-4.6": ("Ideogram\n4.6", "Picture"),
}


# What the workflows that edit say of the result's size, by the model's family.
SIZES = {
    "Qwen-Image-2.1": "The result has the picture's shape and about as many pixels as a square of *resolution*; at 0 "
    "it keeps the picture's size, in whole 32 pixels. *negative_prompt* stays empty.",
    "Ideogram-4.6": "The result has the picture's size.",
}


@dataclasses.dataclass
class Speed:
    """A model with what makes it take so many steps."""

    title: str
    fastest: bool  # which takes the video decoder that is faster and less exact
    model: object  # install.generation_models.DiffusionModel
    adapter: object | None
    levels: tuple  # of the picture or the video, from all noise to none
    sound: tuple  # and of its sound
    cached: object  # install.diffusion.cached: where a file of its is on this Mac
    kind: object  # install.comfyui_models.kind: the folder that a part goes into
    more: str = ""  # what it is for, of MORE
    # Of a model whose levels go by the size: those for a width and a height.
    levels_at: object | None = None

    def file(self, part):
        return Path(self.model.files[f"{part}/model.safetensors"][1]).name

    @property
    def needed(self):
        """Its files: the folder of ComfyUI's models, the repository at its commit and the path in it."""
        parts = ["denoiser", "text_encoder", "pixels"]
        parts += ["audio"] * self.model.video + ["fast_pixels"] * self.fastest
        paths = [f"{part}/model.safetensors" for part in parts]
        if self.adapter:
            paths += [path for path, _ in reversed(self.adapter.loras)]
        for path in paths:
            yield self.kind(path), *self.model.files[path]

    @property
    def loras(self):
        """Files and strengths, in the order of `splash generate`."""
        own = self.adapter.loras if self.adapter else []
        return [(Path(self.model.files[path][1]).name, by) for path, by in own]


def speeds(without):
    """Those of the models in int8. The 16-bit files go into the same workflows. without: gets
    the words for a model that is left out, as the file that states its noise levels is not here."""
    sys.path.insert(0, str(ROOT))
    try:
        return list(_speeds(without))
    finally:  # its `server` is not that of our tests
        sys.path.remove(str(ROOT))
        for name in [
            n for n in sys.modules if n.split(".")[0] in ("install", "server")
        ]:
            del sys.modules[name]


def _speeds(without):
    from install import comfyui_models, diffusion, generation_models
    from server import denoising

    def along(steps, which):
        return tuple(step[which] for step in steps) + (0.0,)

    names = {
        "Comfy-Org/MiniMax-H3": "MiniMax-H3-Video",
        "Comfy-Org/MiniMax-H3:Ref2VA": "MiniMax-H3-Video-from-Pictures",
        "Comfy-Org/MiniMax-H3-Image": "MiniMax-H3-Image",
        "Comfy-Org/Qwen-Image-2.1:Turbo": "Qwen-Image-2.1-Turbo",
        "Comfy-Org/Z-Image-Turbo": "Z-Image-Turbo",
        "ideogram-ai/Ideogram-4.6-dev-Comfy": "Ideogram-4.6",
    }
    for model in generation_models.MODELS:
        if not model.quantized:
            continue
        found = [(a, denoising.adapter_steps(a)) for a in model.adapters]
        at = None
        if model.schedule:

            def at(size, schedule=model.schedule):
                return along(denoising.scheduled_steps(schedule, size), "sigma")

        if model.levels:
            found.insert(0, (None, denoising.listed_steps(model.levels)))
        elif model.schedule:
            found.insert(0, (None, denoising.scheduled_steps(model.schedule, SIZE)))
        elif not model.adapters:  # its file states them
            file = diffusion.cached(*model.files["denoiser/model.safetensors"])
            if not file:
                without(f"{model.name}: its file is not here to state its noise levels")
                continue
            found.insert(0, (None, denoising.stated_steps(file)))
        for adapter, steps in found:
            name = names[model.name]
            end = ENDS.get(name, {}).get(len(steps))
            if end is None and model.steps and len(steps) != model.steps[0]:
                continue
            end = end or ""
            speed = Speed(
                name + end,
                bool(end),
                model.with_steps(len(steps)),
                adapter,
                along(steps, "sigma"),
                along(steps, "audio_sigma"),
                diffusion.cached,
                comfyui_models.kind,
                levels_at=at,
            )
            yield speed
            for more in MORE.get(speed.title, ()):
                yield dataclasses.replace(speed, title=speed.title + more, more=more)


def node(kind, title=None, **inputs):
    """title: what the page calls it where ComfyUI's own name does not tell it from another."""
    made = {"class_type": kind, "inputs": inputs}
    return made | {"_meta": {"title": title}} if title else made


def graph(speed, prompt=None, seed=1):
    """The workflow as ComfyUI runs it."""
    model, video = speed.model, speed.model.video
    references = video and model.references
    edits = speed.more == EDIT
    prompt = prompt or (VIDEO if video else CHANGE if edits else PICTURE)
    width, height = model.size if video else SIZE
    kind = {
        "Qwen-Image-2.1": "qwen_image",
        "Z-Image": "lumina2",
        "Ideogram-4.6": "ideogram4",
    }
    nodes = {
        "model": node(
            "SplashModelLoader",
            model_name=speed.file("denoiser"),
        ),
        "clip": node(
            "SplashCLIPLoader",
            clip_name=speed.file("text_encoder"),
            type=kind.get(model.family.name, "minimax"),
        ),
        "vae": node(
            "SplashVAELoader",
            title="Load VAE (Splash): video" if video else None,
            vae_name=speed.file("pixels"),
        ),
    }
    last = ["model", 0]
    if video:  # for its switch, which the block shows
        nodes["options"] = node(
            "SplashOptions",
            model=last,
            attention_activations="Default",
            neural_engine=True,
            sparse_attention=False,
        )
        last = ["options", 0]
    if edits:
        nodes["picture"] = node("LoadImage", image="example.png")
    for number, (file, strength) in enumerate(speed.loras):
        nodes[f"lora {number}"] = node(
            "LoraLoaderModelOnly",
            title=f"LoRA for {len(speed.levels) - 1} steps"
            if strength > 0
            else f"LoRA that takes off the {len(model.levels)} steps: leave it",
            model=last,
            lora_name=file,
            strength_model=strength,
        )
        last = [f"lora {number}", 0]
    clip, vae = ["clip", 0], ["vae", 0]
    if video:
        shifts = speed.adapter.video_shift, speed.adapter.audio_shift
        if shifts != SHIFTS:
            nodes["shift"] = node(
                "MiniMaxH3SigmaShift",
                model=last,
                shift_video=shifts[0],
                shift_audio=shifts[1],
            )
            last = ["shift", 0]
        size = dict(width=width, height=height, length=FRAMES)
        nodes["sound vae"] = node(
            "SplashVAELoader",
            title="Load VAE (Splash): sound",
            vae_name=speed.file("audio"),
        )
        if speed.fastest:  # it decodes alone, and the other encodes what is given
            nodes["fast vae"] = node(
                "SplashVAELoader",
                title="Load VAE (Splash): video, faster",
                vae_name=speed.file("fast_pixels"),
            )
        if references:
            nodes["picture"] = node("LoadImage", image="example.png")
            nodes["text"] = node(
                "MiniMaxH3ReferenceToVideo",
                clip=clip,
                vae=vae,
                prompt=prompt.replace("A red fox", "<Picture 1>"),
                ref_image_size="match",
                **size,
                **{"ref_images.ref_image_0": ["picture", 0]},
            )
        else:
            given = {}
            if speed.more == FRAMES_GIVEN:
                for frame in ("first_frame", "last_frame"):
                    nodes[frame] = node("LoadImage", image="example.png")
                    given[frame] = [frame, 0]
            nodes["text"] = node(
                "MiniMaxH3ImageToVideo",
                clip=clip,
                vae=vae,
                prompt=prompt,
                **size,
                **given,
            )
        latent = ["text", 1]
    elif model.family.name == "MiniMax-H3":
        nodes["text"] = node(
            "MiniMaxH3ImageConditioning",
            clip=clip,
            vae=vae,
            prompt=prompt,
            width=width,
            height=height,
        )
        latent = ["text", 1]
    elif edits and model.family.name == "Qwen-Image-2.1":
        nodes["text"] = node(
            "TextEncodeQwenImage21",
            clip=clip,
            prompt=prompt,
            negative_prompt="",
            resolution=1024,
            vae=vae,
            **{"images.image_1": ["picture", 0]},
        )
        latent = ["text", 2]
    else:
        nodes["text"] = node("CLIPTextEncode", clip=clip, text=prompt)
        if model.schedule and not edits:  # which goes by the size too: one for both
            nodes["size"] = node(
                "ResolutionSelector",
                aspect_ratio="1:1 (Square)",
                megapixels=width * height / 1024**2,
                multiple=32,
            )
            width, height = ["size", 0], ["size", 1]
        empty = {
            "Qwen-Image-2.1": "EmptyLatentImage",
            "Z-Image": "EmptySD3LatentImage",
            "Ideogram-4.6": "EmptyFlux2LatentImage",
        }
        nodes["latent"] = node(
            empty[model.family.name], width=width, height=height, batch_size=1
        )
        latent = ["latent", 0]
    conditioning = ["text", 0]
    if edits and model.family.name == "Ideogram-4.6":
        # At the picture's own size, but for what is over whole 32 pixels.
        nodes["scaled"] = node(
            "ResizeImageMaskNode",
            input=["picture", 0],
            resize_type="stretch to multiple",
            scale_method="lanczos",
            **{"resize_type.multiple": 32},
        )
        nodes["reference"] = node(
            "ReferenceMultiLatent",
            positive=conditioning,
            vae=vae,
            resolution="keep resolution",
            **{"images.image0": ["scaled", 0]},
        )
        nodes["size"] = node("GetImageSize", image=["scaled", 0])
        del nodes["latent"]
        conditioning, latent = ["reference", 0], ["reference", 2]
        width, height = ["size", 0], ["size", 1]
    if model.schedule:
        s = model.schedule
        nodes["levels"] = node(
            "Ideogram4Scheduler",
            steps=s.steps,
            width=width,
            height=height,
            mu=s.mean,
            std=s.deviation,
            alpha=s.growth,
        )
    else:
        nodes["levels"] = node(
            "ManualSigmas", sigmas=", ".join(f"{x:.9g}" for x in speed.levels)
        )
    # All are distilled: no negative prompt, which would take as long again.
    nodes |= {
        "guider": node("BasicGuider", model=last, conditioning=conditioning),
        "sampler": node(
            "KSamplerSelect",
            sampler_name="lcm" if speed.adapter and speed.adapter.renoise else "euler",
        ),
        "noise": node("RandomNoise", noise_seed=seed),
        "sample": node(
            "SamplerCustomAdvanced",
            noise=["noise", 0],
            guider=["guider", 0],
            sampler=["sampler", 0],
            sigmas=["levels", 0],
            latent_image=latent,
        ),
        "decode": node(
            "VAEDecode",
            samples=["sample", 0],
            vae=["fast vae", 0] if speed.fastest else vae,
        ),
    }
    if not video:
        made = ["decode", 0]
        if edits and model.family.name == "Ideogram-4.6":
            nodes["snapback"] = node(
                "Ideogram46Snapback",
                image=made,
                reference=["picture", 0],
                change_threshold=15.0,
                blur=8.0,
                feather=60.0,
                shade_match=True,
            )
            made = ["snapback", 0]
        nodes["save picture"] = node("SaveImage", images=made, filename_prefix="splash")
        return nodes
    nodes["sound"] = node("VAEDecodeAudio", samples=["sample", 0], vae=["sound vae", 0])
    nodes["video"] = node(
        "CreateVideo", images=["decode", 0], fps=24.0, audio=["sound", 0]
    )
    nodes["save"] = node(
        "SaveVideo",
        video=["video", 0],
        filename_prefix="splash",
        format="auto",
        **{"format.codec": "auto"},
    )
    return nodes


# The number of a node by what it is here, the same in all workflows: ComfyUI's page shows the
# picture of a node on whatever has its number in another workflow that is open.
NUMBERS = {
    name: number
    for number, name in enumerate(
        ("note", "model", "options", "lora 0", "lora 1", "clip", "vae", "sound vae")
        + ("fast vae", "picture", "first_frame", "last_frame", "text", "latent")
        + ("scaled", "reference", "size", "shift", "levels", "guider", "sampler")
        + ("noise", "sample", "decode", "snapback", "save picture", "sound", "video")
        + ("save", "block"),
        1,
    )
}
CHOICE = "COMFY_DYNAMICCOMBO_V3"  # which has inputs of its own for each choice
WIDGETS = ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", CHOICE)


def default_of(type_, options):
    choices = type_ if isinstance(type_, list) else options.get("options", ())
    first = next(iter(choices), None)
    return options.get("default", first["key"] if type_ == CHOICE else first)


def inputs_of(inputs, given, before=""):
    """An input's name, type and options, in the order in which ComfyUI's page has them, for a
    node that is `given` some."""
    for part in ("required", "optional"):
        for name, (type_, *more) in inputs.get(part, {}).items():
            name, options = before + name, more[0] if more else {}
            yield name, type_, options
            if type_ == CHOICE:
                key = given.get(name, default_of(type_, options))
                chosen = next(o for o in options["options"] if o["key"] == key)
                yield from inputs_of(chosen["inputs"], given, f"{name}.")


def is_widget(type_, options):
    return (isinstance(type_, list) or type_ in WIDGETS) and not options.get(
        "forceInput"
    )


def address(source, file, way):
    """Of a file on the Hub: its page (blob), or itself (resolve)."""
    return f"https://huggingface.co/{source.repo}/{way}/{source.revision}/{file}"


def note(speed):
    """What a workflow says of itself, a line for each paragraph: its steps, what is to know of its
    nodes, and its files and where they come from. The page has each line in its own language too
    (locales/LANGUAGE/main.json, web/workflows.js)."""
    lines = [f"**{speed.title}**: {len(speed.levels) - 1} steps, no negative prompt."]
    nodes = graph(speed)
    if len(speed.loras) > 1:
        lines.append(
            "Leave the LoRA at -1 as it is: it takes the training for "
            f"{len(speed.model.levels)} steps off the model, which the other LoRA replaces."
        )
    if "length" in nodes["text"]["inputs"]:
        lines.append(
            "*length* counts frames, 24 a second: 124 are 5 seconds, and each step is 17."
        )
        lines.append(
            "*sparse_attention* makes the video sooner, one of 6 steps in about three quarters of the "
            "time, with other details."
        )
    if speed.fastest:
        lines.append(
            f"It decodes with `{speed.file('fast_pixels')}`, which is faster and less exact. For the "
            f"exact pictures connect *VAE Decode* to the loader of `{speed.file('pixels')}`."
        )
    if speed.more == EDIT:
        lines += [
            "Put the picture to edit into *Load Image*, and say in the prompt what is to change.",
            SIZES[speed.model.family.name],
        ]
    if "snapback" in nodes:
        lines.append(
            "*Ideogram 4.6 Snapback* puts back the pixels that the edit did not mean to change, as "
            "Splash does by itself. For all pixels as the model made them connect *VAE Decode* to the "
            "block's end, which is `splash generate --no-snapback`."
        )
    if speed.more == FRAMES_GIVEN:
        lines.append(
            "Put the first and the last frame into the two *Load Image*, of the video's shape. One of "
            "them alone will do."
        )
    lines.append(
        "All else is inside of the block, which the icon at its corner opens: the loaders, LoRAs, "
        "noise levels and the sampler."
    )
    lines.append(
        "**Its files.** ComfyUI offers to download those that are missing as the workflow opens. A "
        "file that you have already goes into its folder in ComfyUI's `models`:"
    )
    files = [
        f"- `{folder}`: [{Path(file).name}]({address(source, file, 'blob')})"
        for folder, source, file in speed.needed
    ]
    license_ = f"[The model's license]({speed.model.license})"
    return "\n\n".join([*lines, "\n".join(files), license_])


# Where nodes stand: a column for the files, one for what to make, one for how, and one for the
# result, so that all of a workflow opens at a zoom at which it can be read. Each column's width,
# and its nodes from top to bottom; the last has the others.
COLUMNS = (
    (
        380,
        (
            "SplashModelLoader",
            "SplashOptions",
            "LoraLoaderModelOnly",
            "SplashCLIPLoader",
            "SplashVAELoader",
        ),
    ),
    (
        460,
        (
            "TextEncode",
            "CLIPTextEncode",
            "MiniMaxH3Image",
            "MiniMaxH3Ref",
            "LoadImage",
            "ResizeImage",
            "ReferenceMultiLatent",
            "GetImageSize",
            "ResolutionSelector",
            "Empty",
        ),
    ),
    (
        330,
        (
            "MiniMaxH3SigmaShift",
            "BasicGuider",
            "ManualSigmas",
            "Ideogram4Scheduler",
            "KSamplerSelect",
            "RandomNoise",
            "SamplerCustomAdvanced",
        ),
    ),
    (460, ("",)),
)
BESIDE, BELOW, TITLE = 60, 20, 30  # what is between nodes, and the title above each
# The room that a node needs beside its slots and widgets: for a prompt, for what it shows, and for
# the text under a loader.
ROOM = {
    "SplashModelLoader": 50,
    "SplashCLIPLoader": 50,
    "SplashVAELoader": 50,
    "LoadImage": 235,
    "ReferenceMultiLatent": 20,
    "ResolutionSelector": 24,
    "SaveImage": 460,
    "SaveVideo": 300,
}


def standing(entries, texts):
    """Gives each node its place and size. `texts`: how many texts of several lines each has."""
    columns = [[] for _ in COLUMNS]
    for entry in entries:
        kind = entry["type"]
        column, row = next(
            (column, row)
            for column, (_, kinds) in enumerate(COLUMNS)
            for row, start in enumerate(kinds)
            if kind.startswith(start)
        )
        columns[column].append((row, entry["id"], entry))
    left = 0
    for (width, _), column in zip(COLUMNS, columns, strict=True):
        top = 0
        for _, _, entry in sorted(column, key=lambda each: each[:2]):
            many = texts[entry["id"]]
            slots = max(len(entry["inputs"]), len(entry["outputs"]))
            height = 20 * slots + 24 * (len(entry["widgets_values"]) - many) + 14
            height += 140 * many + ROOM.get(entry["type"], 0)
            entry["pos"], entry["size"] = [left, top], [width, height]
            top += height + TITLE + BELOW
        left += width + BESIDE
        yield top


# What stands outside of the block: what one gives it, and what it makes.
OUTSIDE = ("picture", "first_frame", "last_frame", "save picture", "save")
# What the block shows of the nodes in it, in this order.
SHOWN = ("text", "prompt", "aspect_ratio", "megapixels", "width", "height", "length")
SHOWN += ("sparse_attention", "noise_seed", "control_after_generate")
GIVEN, MADE = -10, -20  # the ends of a subgraph, as nodes in its links


def folded(nodes, made, links, texts, title):
    """The nodes in one block, as ComfyUI's page has a subgraph: its definition, and the nodes and
    links that stand outside of it, the block among them."""
    names = {NUMBERS[name]: name for name in nodes}
    entries = {names[entry["id"]]: entry for entry in made}
    outside = [entries[name] for name in OUTSIDE if name in entries]
    inside = [entry for entry in made if entry not in outside]
    outer = {entry["id"] for entry in outside}
    made_of = str(uuid.uuid5(uuid.NAMESPACE_URL, f"splash/{title}"))
    block = {
        "id": NUMBERS["block"],
        "type": made_of,
        "pos": [0, 0],
        "size": [420, 420],
        "flags": {},
        "order": len(outside),
        "mode": 0,
        "inputs": [],
        "outputs": [],
        "properties": {},
        "widgets_values": [],
    }
    ends, within, without = {"inputs": [], "outputs": []}, [], []
    ports = {}  # by the slot outside that gives one, or the slot inside that makes it
    last = len(links)

    def port(end, key, name, type_):
        if key not in ports:
            ports[key] = len(ends[end])
            said = str(uuid.uuid5(uuid.NAMESPACE_URL, f"splash/{title}/{end}/{name}"))
            ends[end].append({"id": said, "name": name, "type": type_, "linkIds": []})
            block[end].append(
                {"name": name, "type": type_}
                | ({"link": None} if end == "inputs" else {"links": []})
            )
        return ports[key]

    for number, start, slot, end, to, type_ in links:
        inner = dict(id=number, origin_id=start, origin_slot=slot)
        inner |= dict(target_id=end, target_slot=to, type=type_)
        if start in outer:
            given = entries[names[start]]["outputs"][slot]["type"]
            at = port("inputs", (start, slot), names[start], given)
            inner |= dict(origin_id=GIVEN, origin_slot=at)
            ends["inputs"][at]["linkIds"].append(number)
            if block["inputs"][at]["link"] is None:
                last += 1
                block["inputs"][at]["link"] = last
                without.append([last, start, slot, block["id"], at, given])
        elif end in outer:
            at = port("outputs", (start, slot), type_, type_)
            inner |= dict(target_id=MADE, target_slot=at)
            ends["outputs"][at]["linkIds"].append(number)
            last += 1
            block["outputs"][at]["links"].append(last)
            without.append([last, block["id"], at, end, to, type_])
        within.append(inner)
    for entry in made:
        for input_ in entry["inputs"]:
            input_["link"] = None
    by_number = {entry["id"]: entry for entry in made}
    for link in within:
        if link["origin_id"] != GIVEN:
            slots = by_number[link["origin_id"]]["outputs"]
            slots[link["origin_slot"]]["links"].append(link["id"])
        if link["target_id"] != MADE:
            by_number[link["target_id"]]["inputs"][link["target_slot"]]["link"] = link[
                "id"
            ]
    for number, start, slot, end, to, _ in without:
        if start in outer:
            by_number[start]["outputs"][slot]["links"].append(number)
        if end in outer:
            by_number[end]["inputs"][to]["link"] = number
    shows = []
    for widget in SHOWN:
        for name, each in nodes.items():
            has = widget == "control_after_generate" and name == "noise"
            value = each["inputs"].get(widget)
            if name not in OUTSIDE and (
                has or not (value is None or isinstance(value, list))
            ):
                shows.append([str(NUMBERS[name]), widget])
    block["properties"]["proxyWidgets"] = shows
    list(standing(inside, texts))
    right = sum(width + BESIDE for width, _ in COLUMNS)
    top = 0
    for entry in outside:  # what is given at the left, what is made at the right
        kind = entry["type"]
        size = 460 if kind.startswith("Save") else 320
        entry["size"] = [size, 60 + ROOM.get(kind, 0)]
        if kind.startswith("Save"):
            entry["pos"] = [block["size"][0] + BESIDE, 0]
        else:
            entry["pos"] = [0, block["size"][1] + TITLE + BELOW + top]
            top += entry["size"][1] + TITLE + BELOW
    definition = {
        "id": made_of,
        "version": 1,
        "state": {
            "lastGroupId": 0,
            "lastNodeId": NUMBERS["block"],
            "lastLinkId": last,
            "lastRerouteId": 0,
        },
        "revision": 0,
        "config": {},
        "name": title,
        "inputNode": {"id": GIVEN, "bounding": [-220, 0, 160, 80]},
        "outputNode": {"id": MADE, "bounding": [right, 0, 160, 80]},
        **ends,
        "widgets": [],
        "nodes": inside,
        "links": within,
        "groups": [],
        "extra": {},
    }
    return definition, [*outside, block], without


def page(nodes, info, speed):
    """The workflow as ComfyUI's page opens it: a block of nodes with places and links, what it is
    given and what it makes, and a note. A loader says where its file is from, and the page offers
    to download one that is missing."""
    text = note(speed)
    files = {
        Path(file).name: {
            "name": Path(file).name,
            "url": address(source, file, "resolve"),
            "directory": folder,
        }
        for folder, source, file in speed.needed
    }
    numbers = {name: NUMBERS[name] for name in ("note", *nodes)}
    made, links, texts = [], [], {}
    for order, (name, each) in enumerate(nodes.items()):
        kind, given = each["class_type"], dict(each["inputs"])
        entry = {
            "id": numbers[name],
            "type": kind,
            "flags": {},
            "order": order,
            "mode": 0,
            "properties": {"Node name for S&R": kind},
            "inputs": [],
            "widgets_values": [],
        }

        def link(slot, type_, value, entry=entry):
            links.append(
                [len(links) + 1, numbers[value[0]], value[1], entry["id"], slot, type_]
            )
            return len(links)

        if "_meta" in each:
            entry["title"] = each["_meta"]["title"]
        for input_, type_, options in inputs_of(info[kind]["input"], each["inputs"]):
            if options.get("socketless"):  # what the page alone shows
                continue
            value = given.pop(input_, None)
            if is_widget(type_, options):
                default = default_of(type_, options)
                linked = isinstance(value, list)
                entry["widgets_values"].append(
                    default if value is None or linked else value
                )
                if linked:  # another node says it, and not the widget
                    slot = {"name": input_, "type": type_, "widget": {"name": input_}}
                    slot["link"] = link(len(entry["inputs"]), type_, value)
                    entry["inputs"].append(slot)
                if options.get("control_after_generate"):
                    entry["widgets_values"].append("randomize")
                continue
            grown = {k: v for k, v in given.items() if k.startswith(f"{input_}.")}
            for k, v in grown.items():  # an input that grows with what it is given
                slot = {
                    "name": k,
                    "type": info[nodes[v[0]]["class_type"]]["output"][v[1]],
                }
                slot["link"] = link(len(entry["inputs"]), slot["type"], given.pop(k))
                entry["inputs"].append(slot)
            if grown or (value is None and str(type_).startswith("COMFY_")):
                continue
            slot = {"name": input_, "type": type_, "link": None}
            if value is not None:
                slot["link"] = link(len(entry["inputs"]), type_, value)
            entry["inputs"].append(slot)
        assert not given, (kind, given)
        named = [files[v] for v in entry["widgets_values"] if v in files]
        if named:
            entry["properties"]["models"] = named
        about = info[kind]
        entry["outputs"] = [
            {"name": n, "type": t, "links": []}
            for n, t in zip(about["output_name"], about["output"], strict=True)
        ]
        texts[entry["id"]] = sum(
            bool(options.get("multiline"))
            for _, _, options in inputs_of(info[kind]["input"], each["inputs"])
        )
        made.append(entry)
    block, shown, links = folded(nodes, made, links, texts, speed.title)
    made = shown
    made.append(
        {
            "id": numbers["note"],
            "type": "MarkdownNote",
            "pos": [-(460 + BESIDE), 0],
            "size": [460, 60 + 15 * len(text.splitlines())],
            "flags": {},
            "order": len(made),
            "mode": 0,
            "inputs": [],
            "outputs": [],
            "properties": {},
            "widgets_values": [text],
        }
    )
    return {
        "last_node_id": NUMBERS["block"],
        "last_link_id": block["state"]["lastLinkId"],
        "nodes": made,
        "links": links,
        "groups": [],
        "definitions": {"subgraphs": [block]},
        "config": {},
        "extra": {"splash": True},  # by which web/workflows.js knows them
        "version": 0.4,
    }


# The app icon's colours in sRGB, and its mark.
TOP, BOTTOM, MARK, PALE = (0, 54, 83), (0, 35, 53), (0, 233, 226), (168, 196, 208)
ICON = ROOT / "app/AppIcon.icon/Assets/mark.svg"


def card(speed):
    """What ComfyUI's list of templates shows of a workflow: drawn, as the licenses of most of the
    models cover what they make."""
    from PIL import Image, ImageChops, ImageDraw, ImageFont

    side, fine = 400, 3  # drawn larger, for smooth edges
    base = next(name for name in MAKES if speed.title.startswith(name))
    edits = speed.more == EDIT
    (name, makes), pace = (
        MAKES[base],
        speed.title[len(base) :].strip("-").replace("-", " "),
    )
    steps = f"{len(speed.levels) - 1} steps"
    width, height = speed.model.size if speed.model.video else SIZE
    size = f"{width} x {height}" + (f", {FRAMES // 24} s" if speed.model.video else "")

    shade = Image.linear_gradient("L").resize((side * fine, side * fine))
    made = Image.composite(
        Image.new("RGB", shade.size, BOTTOM), Image.new("RGB", shade.size, TOP), shade
    )
    corner, scale = ((side - 116) * fine, 14 * fine), 100 * fine / 1024
    mark = Image.new("1", made.size)
    outlines = ICON.read_text().partition(' d="')[2].partition('"')[0]
    for outline in outlines.split("Z")[:-1]:  # those within another are holes
        points = outline.replace("M", " ").replace("L", " ").split()
        points = [corner[k % 2] + float(x) * scale for k, x in enumerate(points)]
        shape = Image.new("1", made.size)
        ImageDraw.Draw(shape).polygon(points, fill=1)
        mark = ImageChops.logical_xor(mark, shape)
    made.paste(MARK, mask=mark)
    draw = ImageDraw.Draw(made)

    def write(text, top, size, colour):
        font = ImageFont.load_default(size * fine)
        draw.text((28 * fine, top * fine), text, colour, font, stroke_width=size // 26)
        return font.getlength(text) / fine

    top = 112
    for line in name.split("\n"):
        assert write(line, top, 52, "white") < side - 40, line
        top += 60
    write(" \u00b7 ".join(filter(None, (pace, steps))), top + 18, 32, MARK)
    if edits:
        makes, size = "Picture, edited", "in its own shape"
    lines = [*makes.split("\n"), size]
    for number, line in enumerate(lines):
        write(line, side - 52 - 36 * (len(lines) - 1 - number), 27, PALE)
    return made.resize((side, side), Image.LANCZOS)


def main(comfyui):
    chosen = speeds(sys.exit)  # before any of the old ones goes
    sys.path.insert(0, str(ROOT / "dev/tests/comfyui"))
    import server

    server.use(comfyui)
    comfy = server.ComfyUI(comfyui)  # for its nodes alone: it loads no model
    try:
        info = server.ask("/object_info")
    finally:
        comfy.end()
    FOLDER.mkdir(exist_ok=True)
    for old in (*FOLDER.glob("*.json"), *FOLDER.glob("*.jpg")):
        old.unlink()
    for speed in chosen:
        made = page(graph(speed), info, speed)
        text = json.dumps(made, indent=2, ensure_ascii=False)
        (FOLDER / f"{speed.title}.json").write_text(text + "\n")
        # The page asks for this kind alone of a plugin's templates.
        card(speed).save(FOLDER / f"{speed.title}.jpg", quality=85, optimize=True)
        print(speed.title)


if __name__ == "__main__":
    main(*sys.argv[1:])
