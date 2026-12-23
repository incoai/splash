"""The denoisers that Splash's engine computes: what ComfyUI hands to each, as one
sequence of rows.

The engine knows nothing of latents, references or keyframes. It gets the rows that the
checkpoint's own input layers take, what each stretch of them is, and the place of each
row; it gives back the output's rows as the checkpoint's output layer makes them. So
sizes, references, windows, moved positions and masks need nothing in the engine that
one picture of a prompt does not.
"""

import inspect
from dataclasses import dataclass, field

import torch
from comfy.ldm.common_dit import pad_to_patch_size
from comfy.ldm.ideogram4.model import ASSISTANT_PROMPT_TOKENS, IMAGE_POSITION_OFFSET
from comfy.ldm.minimax.model import (
    AUDIO_COND_TIMESTEP,
    SEG_TAG,
    VISUAL_COND_TIMESTEP,
    PackedLayout,
    mask_row_values,
    pack_audio,
    patchify_video,
    pdd_grid,
    time_shift_sigma,
    unpack_audio,
    unpatchify_video,
)

from . import controls


@dataclass
class Sequence:
    """The rows of one picture or video of a batch, but for the output's own values.

    A stretch is `rows` of the `text`, of what is `given`, of a learned filler (`pad`, its name)
    or of the output. `kind`: 0 for pictures, 1 for text and 2 for sound, where the model tells
    them apart. Its noise level is the step's, or its sound's, and at the most `most`."""

    stretches: list = field(default_factory=list)
    places: list = field(default_factory=list)  # [row][3] each
    text: torch.Tensor | None = None  # [token][value]
    given: list = field(default_factory=list)  # rows, a tensor for each stretch of them
    video: list | None = (
        None  # frames, rows and columns of the output's, if it ends with one
    )
    controls: list = field(
        default_factory=list
    )  # what is said of each ControlNet, and its rows

    def add(self, of, places, kind=None, **more):
        stretch = {"of": of, "rows": len(places)} | (
            {} if kind is None else {"kind": kind}
        )
        self.stretches.append(stretch | more)
        self.places.append(places)

    def message(self):
        text = [] if self.text is None else list(self.text.shape)
        given = [list(rows.shape) for rows in self.given]
        more = {"video": self.video} if self.video else {}
        if self.controls:
            more["controls"] = [about for about, _ in self.controls]
        return {"stretches": self.stretches, "text": text, "given": given} | more

    def tensors(self):
        text = [] if self.text is None else [self.text]
        return [
            *text,
            *self.given,
            *(rows for _, rows in self.controls),
            torch.cat([p.to("cpu", torch.float32) for p in self.places]),
        ]

    def add_control(self, name, control, row):
        """A ControlNet by the engine's name for it, for one of a batch."""
        rows = control.rows[row if len(control.rows) > 1 else 0]
        about = {
            "control": name,
            "strength": control.strength,
            "after": control.after,
            "rows": list(rows.shape),
        }
        self.controls.append((about, rows))

    def same(self, other):
        if self.message() != other.message():
            return False
        return all(
            a is b or torch.equal(a, b.to(a.device, a.dtype))
            for a, b in zip(self.tensors(), other.tensors(), strict=True)
        )


def line(count, start=0, device=None):
    """Places that move on along all three axes alike."""
    steps = torch.arange(start, start + count, dtype=torch.float32, device=device)
    return steps[:, None].expand(count, 3)


def grid(time, down, across):
    """The places of a picture's lines and columns at one time."""
    down, across = (
        torch.as_tensor(side, dtype=torch.float32) for side in (down, across)
    )
    y, x = torch.meshgrid(down, across, indexing="ij")
    return torch.stack([torch.full_like(y, time), y, x], -1).view(-1, 3)


# The parameters of every forward of ComfyUI's that the engine is told of.
COMMON = "x", "timestep", "timesteps", "context", "transformer_options"


def by_name(forward, module, args, kwargs):
    """What ComfyUI passes to a module's forward, by the names that this has for it."""
    bound = inspect.signature(forward).bind(module, *args, **kwargs)
    bound.apply_defaults()
    named = dict(bound.arguments)
    named.pop("self")
    return named | named.pop("kwargs", {})


def _given(value, default):
    """Whether a call says something by this."""
    if torch.is_tensor(value):
        return True
    empty = value is None or isinstance(value, (list, tuple, dict)) and not value
    return not empty and value != default


class Family:
    """`rows`: the output's own, a tensor for each stretch of them, for one of a batch; `output`:
    what ComfyUI's forward returns, of the velocities of these rows, x0 - noise, for each of a
    batch. `lists`: the names of the block lists that the engine runs, in order; `takes`: the
    parameters of ComfyUI's forward, beside COMMON, that the engine is told of or that change
    nothing for it; `controls`: the
    ControlNets that the engine takes; `table`: what ComfyUI calls the rotations that it
    hands each block."""

    name = ""
    videos = False
    lists = ()
    takes = ()
    controls = None
    table = None

    def title(self, model):
        """What the user calls it."""
        return self.name

    def call(self, model, args, kwargs):
        return by_name(type(model)._forward, model, args, kwargs)

    def only_comfyui(self, model, call):
        """Why the engine cannot compute this, if so: what ComfyUI's forward has a parameter for,
        in a later ComfyUI too, and the engine is not told of."""
        for name, known in inspect.signature(type(model)._forward).parameters.items():
            if name in COMMON or name in self.takes:
                continue
            if _given(call.get(name), known.default):
                return f"the workflow gives the model `{name}`"
        return None

    def sigma(self, call, row):
        return float(call["timesteps"][row])

    def count(self, call):
        return len(call["x"])

    def frequencies(self, model):
        """How fast each pair of a head turns with a row's place, by axis, if they are known."""
        return None

    def level(self, model, call, row):
        """What a step's message says of its noise level."""
        return {"sigma": self.sigma(call, row)}, []

    def part(self, module, first, count):
        """The name of a part of a module's outputs as LoRAs have it, or none."""
        return None


class QwenImage21(Family):
    name = "Qwen-Image-2.1"
    lists = ("transformer_blocks",)
    # The last is ComfyUI's cache of the prompt's keys, where the engine has its own.
    takes = "ref_latents", "image_slots", "prefix_cache"
    controls = controls.QwenImage21()
    table = "pe"

    def frequencies(self, model):
        rotary = model.pe_embedder
        return [
            float(rotary.theta)
            ** -(torch.arange(0, axis, 2, dtype=torch.float64) / axis)
            for axis in rotary.axes_dim
        ]

    def sequence(self, model, call, row):
        x, text = call["x"], call["context"][row]
        references = [latent[row] for latent in call.get("ref_latents") or ()]
        # A reference without a place in the text comes after it.
        slots = [*(call.get("image_slots") or ()), *[len(text)] * len(references)]
        made, next_place, taken = Sequence(text=text), 0, 0

        def add_text(end):
            nonlocal next_place, taken
            if end > taken:
                made.add("text", line(end - taken, next_place), most=0.0)
                next_place, taken = next_place + end - taken, end

        def add_picture(of, latent, **more):
            nonlocal next_place
            sides = (
                centred(n, m)
                for n, m in zip(latent.shape[-2:], x.shape[-2:], strict=True)
            )
            made.add(of, grid(next_place, *sides), **more)
            next_place += max(latent.shape[-2:])

        for slot, latent in zip(slots, references, strict=False):
            add_text(slot)
            made.given.append(latent.flatten(1).T)
            add_picture("given", latent, most=0.0)
        add_text(len(text))
        add_picture("output", x)
        return made

    def rows(self, model, call, row):
        return [call["x"][row].flatten(1).T]

    def output(self, model, call, velocities):
        # The one model that predicts noise - x0 itself.
        x = call["x"]
        return torch.stack([-rows.T.reshape(x.shape[1:]) for (rows,) in velocities])

    def part(self, module, first, count):
        if module.endswith(".img_mlp.gate_up") and first in (0, count):
            return module.removesuffix("gate_up") + ("proj" if first else "gate_layer")
        return None


def centred(count, output):
    """Counted from the middle, by half a place where the output's side is odd and this is not."""
    return torch.arange(count) - (count - count // 2) + 0.5 * (count % 2 - output % 2)


class ZImage(Family):
    name = "Z-Image"
    lists = ("noise_refiner", "layers")
    controls = controls.ZImage()
    # Neither of which ComfyUI's forward makes anything of.
    takes = "num_tokens", "attention_mask"

    def only_comfyui(self, model, call):
        if (
            model.dim != 3840
            or model.clip_text_pooled_proj is not None
            or model.masked_pad_multiple
        ):
            return "it is a relative of Z-Image that Splash does not know"
        return super().only_comfyui(model, call)

    def padded(self, model, call):
        return pad_to_patch_size(call["x"], (model.patch_size, model.patch_size))

    def sequence(self, model, call, row):
        text, options = (
            call["context"][row],
            call["transformer_options"].get("rope_options") or {},
        )
        lines, columns = (
            side // model.patch_size for side in self.padded(model, call).shape[-2:]
        )

        def whole(rows):
            return -rows % model.pad_tokens_multiple

        made, after = Sequence(text=text), len(text) + whole(len(text)) + 1

        def times(start, count):
            return grid(0, [0], [0]).repeat(count, 1) + torch.tensor(
                [[1.0, 0, 0]]
            ) * line(count, start)

        made.add("text", times(1, len(text)))
        if whole(len(text)):
            made.add(
                "pad", times(1 + len(text), whole(len(text))), name="cap_pad_token"
            )
        down = torch.arange(lines) * options.get("scale_y", 1.0) + options.get(
            "shift_y", 0.0
        )
        across = torch.arange(columns) * options.get("scale_x", 1.0) + options.get(
            "shift_x", 0.0
        )
        made.add("output", grid(after, down, across))
        if whole(lines * columns):
            made.add("pad", torch.zeros(whole(lines * columns), 3), name="x_pad_token")
        return made

    def rows(self, model, call, row):
        x, p = self.padded(model, call)[row], model.patch_size
        channels, height, width = x.shape
        places = x.view(channels, height // p, p, width // p, p).permute(1, 3, 2, 4, 0)
        return [places.reshape(-1, p * p * channels)]

    def output(self, model, call, velocities):
        height, width = self.padded(model, call).shape[-2:]
        p, (lines, columns) = model.patch_size, call["x"].shape[-2:]
        made = [
            rows.view(height // p, width // p, p, p, -1)
            .permute(4, 0, 2, 1, 3)
            .reshape(-1, height, width)
            for (rows,) in velocities
        ]
        return -torch.stack(made)[..., :lines, :columns]

    def part(self, module, first, count):
        if module.endswith(".attention.qkv") and first in (0, count, 2 * count):
            return module.removesuffix("qkv") + ("to_q", "to_k", "to_v")[first // count]
        return None


class Ideogram(Family):
    name = "Ideogram 4.6"
    lists = ("layers",)
    takes = "attention_mask", "ref_latents"

    def title(self, model):
        return self.name if model.ref_latent_proj is not None else "Ideogram 4.0"

    def only_comfyui(self, model, call):
        if self.title(model) != self.name:
            return f"Splash has {self.name} alone"
        return super().only_comfyui(model, call)

    def sequence(self, model, call, row):
        text, mask, references = (
            call["context"],
            call["attention_mask"],
            call["ref_latents"] or (),
        )
        made, length = Sequence(), 0
        if text is not None:
            length = text.shape[1] - (ASSISTANT_PROMPT_TOKENS if references else 0)
            # Tokens that fill a batch up attend nothing else and nothing attends them.
            kept = (
                torch.arange(length)
                if mask is None
                else mask[row, :length].nonzero()[:, 0].cpu()
            )
            made.text = text[row][kept.to(text.device)]
            made.add("text", line(length)[kept])
        start = length
        for latent in references:
            rows, lines, columns = model._ref_to_tokens(latent[row : row + 1])
            made.given.append(rows[0])
            made.add("given", grid(0, range(lines), range(columns)) + start)
            start += max(lines, columns) + 1
        lines, columns = call["x"].shape[-2:]
        made.add(
            "output", grid(0, range(lines), range(columns)) + IMAGE_POSITION_OFFSET
        )
        return made

    def rows(self, model, call, row):
        return [model._img_to_tokens(call["x"][row : row + 1])[0]]

    def output(self, model, call, velocities):
        return -model._tokens_to_img(
            torch.stack([rows for (rows,) in velocities]), *call["x"].shape[-2:]
        )


class MiniMaxH3(Family):
    """MiniMax-H3 and, without sound, MiniMax-H3-Image."""

    name = "MiniMax-H3"
    videos = True
    lists = ("blocks",)
    takes = "minimax_payload", "denoise_mask", "audio_denoise_mask"
    controls = controls.MiniMaxH3()
    table = "rope_freqs"

    def frequencies(self, model):
        return 3 * [model.rope.inv_freq.double().cpu()]

    def streams(self, call):
        """The video or picture, filled up to whole patches, and the sound."""
        x = call["x"]
        video, sound = x if isinstance(x, (list, tuple)) else (x, None)
        return pad_to_patch_size(video, (1, 2, 2)), sound

    def count(self, call):
        video, _ = self.streams(call)
        if len(video) != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        return 1

    def sequence(self, model, call, row):
        payload, (video, sound) = call["minimax_payload"] or {}, self.streams(call)
        text = call["context"][0]
        size = (len(text), *video.shape[2:], 0 if sound is None else sound.shape[-1])
        layout = payload.get("layout")
        if layout is None or layout.signature != size:
            given = {name: payload.get(name) for name in ("keyframes", "refs")}
            layout = PackedLayout(*size, **given)
        call["transformer_options"]["minimax_h3_layout"] = layout
        pictures = model._cond_video_rows(payload, "cpu")
        sounds = None if sound is None else model._cond_audio_rows(payload, "cpu")
        most = {
            0: payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP),
            2: payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP),
        }
        frames, height, width = video.shape[2:]
        made, taken = Sequence(text=text), {0: 0, 2: 0}
        made.video = [frames, height // 2, width // 2]
        for first, end, what in layout.segments:
            places, kind = layout.position_ids[first:end], SEG_TAG[what]
            if what == "text":
                for start, stop, tag in runs(
                    payload.get("text_token_tags"), end - first
                ):
                    made.add("text", places[start:stop], tag)
            elif what in ("video", "audio"):
                made.add("output", places, kind)
            else:
                rows = (sounds if kind == 2 else pictures)[
                    taken[kind] : taken[kind] + end - first
                ]
                taken[kind] += end - first
                made.given.append(rows)
                made.add("given", places, kind, most=1.0 - float(most[kind]))
        return made

    def rows(self, model, call, row):
        video, sound = self.streams(call)
        sounds = [] if sound is None else [pack_audio(sound.to(torch.float32))]
        return [*sounds, patchify_video(video.to(torch.float32), (1, 2, 2))]

    def sigma(self, call, row):
        return max(float(call["timestep"].flatten()[0]) / 1000.0, 1e-6)

    def level(self, model, call, row):
        options, (video, sound) = call["transformer_options"], self.streams(call)
        sigma, sound_sigma = self.sigma(call, row), None
        shift = float(
            options.get("minimax_h3_sigma_shift_video", model.sigma_shift_video)
        )
        if sound is not None:
            other = float(
                options.get("minimax_h3_sigma_shift_audio", model.sigma_shift_audio)
            )
            sound_sigma = float(time_shift_sigma(torch.tensor(sigma), shift, other))
        count, schedule = model.final_layer.pdd_steps, options.get("sample_sigmas")
        levels = getattr(model, "pdd_sigmas", None) or pdd_grid(count, shift)
        said = {"sigma": sigma, "sound_sigma": sound_sigma, "heads": [1.0]}
        if count > 1:
            first, end = intervals(count, levels, sigma, schedule)
            said["heads"] = heads(count, levels, first, end)
            if sound is not None:
                said["sound_heads"] = heads(count, pdd_grid(count, other), first, end)
        # Rows that are partly kept are at levels of their own.
        masks = [None, None]
        if call.get("denoise_mask") is not None:
            masks[1] = mask_row_values(
                call["denoise_mask"][0, 0].float(), *video.shape[2:]
            )
        if call.get("audio_denoise_mask") is not None:
            masks[0] = call["audio_denoise_mask"][0, 0].float().reshape(-1)
        if all(mask is None for mask in masks):
            return said, []
        counts = [0 if sound is None else 2 * sound.shape[-1], video[0, 0].numel() // 4]
        least = (1.0 - AUDIO_COND_TIMESTEP, 1.0 - VISUAL_COND_TIMESTEP)
        levels = [
            torch.full((count,), level)
            if mask is None
            else (mask.cpu() * level).clamp(min=min(low, level))
            for mask, count, level, low in zip(
                masks, counts, (sound_sigma or 0.0, sigma), least, strict=True
            )
        ]
        return said | {"levels": sum(counts)}, [torch.cat(levels)]

    def output(self, model, call, velocities):
        ((*sounds, pictures),), (video, _sound) = velocities, self.streams(call)
        whole, (frames, height, width) = (
            call["x"][0] if sounds else call["x"],
            video.shape[2:],
        )
        made = unpatchify_video(pictures, frames, height // 2, width // 2)
        made = -made[..., : whole.shape[-2], : whole.shape[-1]]
        return [made, -unpack_audio(*sounds)] if sounds else made


def runs(tags, count):
    """The stretches of equal tags: first, end, tag; text where there are none."""
    tags = [1] * count if tags is None else tags.view(-1).tolist()
    starts = [i for i in range(count) if not i or tags[i] != tags[i - 1]]
    return [
        (a, b, int(tags[a])) for a, b in zip(starts, [*starts[1:], count], strict=True)
    ]


def nearest(values, wanted):
    """The place of the value that is the closest to the one wanted."""
    return min(range(len(values)), key=lambda place: abs(values[place] - wanted))


def intervals(count, levels, sigma, schedule):
    """Which of the `count` intervals between `levels` the step from `sigma` on covers: first, end."""
    if schedule is None:
        raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
    steps, levels = schedule.tolist(), levels[: count + 1]
    following = steps[nearest(steps, sigma) + 1 :][:1] or steps[-1:]
    first = min(nearest(levels, sigma), count - 1)
    return first, max(nearest(levels, *following), first + 1)


def heads(count, levels, first, end):
    """How much each output head counts in a step: the first is whole, and each other corrects it
    for its own interval, by the share of the step that this covers."""

    def share(k):
        return (levels[k] - levels[k + 1]) / (levels[first] - levels[end])

    return [1.0] + [share(k) if first <= k < end else 0.0 for k in range(1, count)]


# By what comfy.model_detection calls each.
class MiniMaxH3Image(MiniMaxH3):
    name = "MiniMax-H3-Image"
    videos = False


FAMILIES = {
    "qwen_image21": QwenImage21(),
    "lumina2": ZImage(),
    "ideogram4": Ideogram(),
    "minimax_h3": MiniMaxH3(),
    "minimax_h3_image": MiniMaxH3Image(),
}
