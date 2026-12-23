"""Speaks the protocol of Splash's engine, and computes with ComfyUI's own layers.

It knows of a model what a message says and nothing else: so where the plugin with this
engine makes what ComfyUI makes alone, the messages say all that an engine needs. It is
as slow as ComfyUI, and slower.

REFERENCE_COMFYUI: ComfyUI's folder; REFERENCE_DEVICE: cpu, or gpu; REFERENCE_JOURNAL: a
file that gets a line for each message; REFERENCE_SECONDS: what a step takes at the
least, in 32 parts; REFERENCE_CRASH: the steps, counted over all engines of the journal,
in which it ends itself, or `cancel`: once it is asked to stop; REFERENCE_PROTOCOL: another
version to speak; REFERENCE_REFUSES: to refuse `all` models, a `large` sequence,
`pictures`, or the ControlNets whose files have this in their names.
"""

import dataclasses
import json
import os
import select
import sys
import time
import types
from multiprocessing.shared_memory import SharedMemory

arguments, sys.argv = sys.argv[1:], [sys.argv[0]]
if arguments != ["steps"]:
    sys.exit("usage: reference steps")
if os.environ.get("REFERENCE_DEVICE", "cpu") == "cpu":
    sys.argv.append("--cpu")
sys.path.insert(0, os.environ["REFERENCE_COMFYUI"])
# What ComfyUI prints is not for whoever reads the events.
events, sys.stdout = sys.stdout.buffer, sys.stderr

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import comfy.ldm.ideogram4.model as ideogram  # noqa: E402
import comfy.ldm.minimax.model as minimax  # noqa: E402
import comfy.ldm.qwen_image21.model as qwen  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import torch  # noqa: E402
from comfy.weight_adapter import LoRAAdapter  # noqa: E402

device = comfy.model_management.get_torch_device()
journal = open(os.environ.get("REFERENCE_JOURNAL", os.devnull), "a+")
PARTS = 32
# The modules of a text encoder's layers that take LoRAs.
LORAS = [f"self_attn.{name}_proj" for name in "qkvo"]
LORAS += [f"mlp.{name}_proj" for name in ("gate", "up", "down")]
TYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "I8": torch.int8,
    "U8": torch.uint8,
}


def note(**members):
    journal.write(
        json.dumps({"at": round(time.time(), 3), "engine": os.getpid(), **members})
        + "\n"
    )
    journal.flush()


def tell(event, values=None, **members):
    data = (
        b""
        if values is None
        else values.detach().float().cpu().contiguous().numpy().tobytes()
    )
    events.write(
        json.dumps(
            {"event": event, **members} | ({"bytes": len(data)} if data else {})
        ).encode()
        + b"\n"
    )
    events.write(data)
    events.flush()


def read_bytes(count):
    data = bytearray()
    while len(data) < count:
        if not (part := sys.stdin.buffer.raw.read(count - len(data))):
            sys.exit()
        data += part
    return data


def read(count):
    return (
        torch.frombuffer(read_bytes(count), dtype=torch.float32)
        if count
        else torch.empty(0)
    )


def read_line():
    # Unbuffered, so that select() sees all that is there.
    line = bytearray()
    while not line.endswith(b"\n"):
        if not (byte := sys.stdin.buffer.raw.read(1)):
            sys.exit()
        line += byte
    return json.loads(line)


class Stopped(Exception):
    pass


class Values:
    """The numbers after a message, taken in the order in which it names them."""

    def __init__(self, values):
        self.rest = values

    def take(self, *shape):
        count = torch.Size(shape).numel()
        taken, self.rest = self.rest[:count], self.rest[count:]
        return taken.view(shape)

    def end(self):
        assert not len(self.rest), (
            f"{len(self.rest)} values more than the message names"
        )


class Held:
    """A sequence of rows but for the output's values."""

    def __init__(self, message, values, nets):
        self.set, self.stretches = message["set"], message["stretches"]
        self.text = values.take(*message["text"]) if message["text"] else None
        self.given = [values.take(*shape) for shape in message["given"]]
        self.nets = [
            types.SimpleNamespace(
                name=said["control"],
                net=nets[said["control"]],
                strength=said["strength"],
                after=said["after"],
                rows=values.take(*said["rows"]),
                stream=None,  # its own rows, within a step
            )
            for said in message.get("controls", ())
        ]
        self.places = values.take(sum(s["rows"] for s in self.stretches), 3)
        ends = torch.tensor([s["rows"] for s in self.stretches]).cumsum(0).tolist()
        self.spans = list(zip([0, *ends[:-1]], ends, strict=True))

    def pieces(self, embedded):
        """The rows of every stretch, from an iterator of all rows for each kind of them."""
        taken = dict.fromkeys(embedded, 0)
        for stretch in self.stretches:
            of, count = stretch["of"], stretch["rows"]
            if of == "pad":
                yield embedded["pad"](stretch["name"]).expand(count, -1)
                continue
            yield embedded[of][taken[of] : taken[of] + count]
            taken[of] += count

    def rows_of(self, *kinds):
        return [i for i, s in enumerate(self.stretches) if s["of"] in kinds]


class Reference:
    def __init__(self):
        self.held, self.sets, self.tensors, self.nets = {}, {}, {}, {}
        self.used = self.shared = self.updates = None
        journal.seek(0)
        self.steps = sum(
            '"do": "step"' in line or '"do": "blocks"' in line for line in journal
        )

    # The model and its weights.

    def load(self, message, values):
        if os.environ.get("REFERENCE_REFUSES") == "all":
            raise ValueError("the reference refuses the model")
        if message["kind"] == "text":
            clip = comfy.sd.load_clip(
                [message["model"]],
                clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
                disable_dynamic=True,
            )
            self.patcher, name = clip.patcher, clip.cond_stage_model.clip
            transformer = getattr(clip.cond_stage_model, name).transformer
            self.model = transformer.model
            self.tower = getattr(transformer, "visual", None)
            self.prefix, self.type = f"{name}.transformer.", torch.float32
            self.updates = [
                f"model.layers.{layer}.{part}"
                for layer in range(len(self.model.layers))
                for part in LORAS
            ]
        elif message["kind"] == "pixels":
            self.vae = comfy.sd.VAE(comfy.utils.load_torch_file(message["model"]))
            self.patcher, self.model, self.prefix, self.type = (
                self.vae.patcher,
                self.vae.first_stage_model,
                "",
                self.vae.vae_dtype,
            )
        else:
            # Of a GGUF, the numbers that it stands for (tiny.py).
            file = message["model"].replace(".gguf", ".safetensors")
            self.patcher = comfy.sd.load_diffusion_model(file, disable_dynamic=True)
            self.model, self.prefix = (
                self.patcher.model.diffusion_model,
                "diffusion_model.",
            )
            self.type = self.patcher.model.get_dtype_inference()
            image_model = self.patcher.model.model_config.unet_config["image_model"]
            self.layers = {
                "qwen_image21": Qwen,
                "lumina2": ZImage,
                "ideogram4": Ideogram,
            }.get(image_model, MiniMax)(self)
        self.patcher.detach()
        self.stored = {
            name: value.detach()
            for name, value in self.patcher.model.named_parameters()
        }
        self.fixed = dict(self.patcher.model.named_buffers())
        tell("loaded", **({"updates": self.updates} if self.updates else {}))

    def weights(self, message, values):
        for update in message["updates"]:
            for name in update["tensors"]:
                module = name.partition(".lora_")[0].removesuffix(".alpha")
                if self.updates and module not in self.updates:
                    raise ValueError(f"the reference takes no LoRA of {module}")
            note(
                lora=update["strength"],
                tensors={name: shape for name, (_, shape) in update["tensors"].items()},
            )
        for changed in message["replaced"]:
            note(replaced=changed["tensors"])
        self.sets[message["set"]] = message
        wanted = {
            member["id"]
            for each in self.sets.values()
            for member in (*each["updates"], *each["replaced"])
        }
        self.tensors = {
            number: tensors
            for number, tensors in self.tensors.items()
            if number in wanted
        }
        tell("weights")

    def want(self, member):
        """The tensors of an update or a changed weight, asked for once."""
        number, tensors = member["id"], member["tensors"]
        if number not in self.tensors:
            tell("want", id=number, names=list(tensors))
            answer = read_line()
            if answer["do"] == "cancel":
                raise Stopped
            data, self.tensors[number] = read_bytes(answer["bytes"]), {}
            note(taken=number, bytes=len(data))
            for name, (kind, shape) in tensors.items():
                count = torch.Size(shape).numel()
                self.tensors[number][name] = torch.frombuffer(
                    data, dtype=TYPES[kind], count=count
                ).view(shape)
                data = data[count * TYPES[kind].itemsize :]
        return self.tensors[number]

    def use(self, name):
        if self.used == name:
            return
        message, self.used = self.sets[name], None
        self.patcher.unpatch_model()
        for key, value in self.stored.items():
            comfy.utils.set_attr_param(self.patcher.model, key, value)
        for key, value in self.fixed.items():
            comfy.utils.set_attr(self.patcher.model, key, value)
        self.patcher = self.patcher.clone()
        self.patcher.patches = {}
        for update in message["updates"]:
            tensors = self.want(update)
            for name_ in [n for n in tensors if n.endswith(".lora_A.weight")]:
                module = name_.removesuffix(".lora_A.weight")
                alpha = tensors.get(f"{module}.alpha")
                alpha = None if alpha is None else alpha.item()
                low = LoRAAdapter(
                    set(),
                    (
                        tensors[f"{module}.lora_B.weight"],
                        tensors[name_],
                        alpha,
                        None,
                        None,
                        None,
                    ),
                )
                assert self.patcher.add_patches(
                    {self.target(module): low}, update["strength"]
                ), module
        self.patcher.patches_uuid = object()
        self.patcher.patch_model(device)
        for changed in message["replaced"]:
            tensors = self.want(changed)
            key = next(iter(tensors))
            value, stored = tensors[key], self.stored.get(self.prefix + key)
            if stored is None:
                comfy.utils.set_attr(
                    self.patcher.model, self.prefix + key, value.to(device)
                )
                continue
            if f"{key}_scale" in tensors:
                scale, blocks = (
                    tensors.get(key + end) for end in ("_scale", "_scale_2")
                )
                more = {"scale": scale}
                if blocks is not None:  # NVFP4, whose one scale is the second
                    more = {"scale": blocks, "block_scale": scale}
                params = dataclasses.replace(stored._params, **more)
                value = type(stored)(value, stored._layout_cls, params)
            else:  # the plugin's model may have others than this one, as of a GGUF
                value = value.to(stored.dtype)
            comfy.utils.set_attr_param(
                self.patcher.model, self.prefix + key, value.to(device)
            )
        self.used = name

    def target(self, module):
        """The weight that a LoRA's module is, or a part of it."""
        key = f"{self.prefix}{module}.weight"
        if key in self.stored:
            return key
        whole, part = module.rsplit(".", 1)
        joined, index, parts = {
            "gate_layer": ("gate_up", 0, 2),
            "proj": ("gate_up", 1, 2),
            "to_q": ("qkv", 0, 3),
            "to_k": ("qkv", 1, 3),
            "to_v": ("qkv", 2, 3),
        }[part]
        key = f"{self.prefix}{whole}.{joined}.weight"
        count = self.stored[key].shape[0] // parts
        return key, (0, index * count, count)

    # What it holds and gives back.

    def control(self, message, values):
        refused = os.environ.get("REFERENCE_REFUSES")
        if refused and refused in os.path.basename(message["model"]):
            raise ValueError("the reference refuses the ControlNet")
        import folder_paths
        from comfy_extras.nodes_model_patch import ModelPatchLoader

        # The node looks for a name in ComfyUI's folders.
        folder_paths.get_full_path_or_raise = lambda kind, name: name
        (patcher,) = ModelPatchLoader().load_model_patch(message["model"])
        self.nets[message["name"]] = patcher.model.to(device)
        tell("control")

    def hold(self, message, values):
        rows = sum(stretch["rows"] for stretch in message["stretches"])
        if os.environ.get("REFERENCE_REFUSES") == "large" and rows > 400:
            raise ValueError("it needs 40 GB of memory, and 12 GB are free")
        self.held[message["name"]] = Held(message, values, self.nets)
        tell("held")

    def drop(self, message, values):
        name = message["name"]
        if self.nets.pop(name, None):
            goes = [n for n, h in self.held.items() if name in [c.name for c in h.nets]]
            for held in goes:
                del self.held[held]
        elif self.held.pop(name, None) is None:
            del self.sets[name]
        tell("dropped")

    def shrink(self, message, values):
        tell("shrunk", freed=0)

    def share(self, message, values):
        self.shared = SharedMemory(message["name"])
        # It goes with the plugin, which unlinks it at once.
        from multiprocessing.resource_tracker import unregister

        unregister(self.shared._name, "shared_memory")
        tell("shared")

    # Work.

    def step(self, message, values):
        self.begin()
        held = self.held[message["held"]]
        self.use(held.set)
        shapes = self.layers.shapes(held)
        rows = [values.take(*shape) for shape in shapes]
        level = self.layers.level(held, message, values)
        x = self.layers.start(held, rows, level)
        for names in self.layers.lists:
            x = self.layers.enter(names, x, held)
            x = self.layers.run_all(names, x, held, level)
        made = self.layers.finish(x, held, level, message)
        tell("velocity", torch.cat([rows.float().reshape(-1) for rows in made]))

    def blocks(self, message, values):
        self.begin()
        held = self.held[message["held"]]
        self.use(held.set)
        level = self.layers.level(held, message, values)
        place = torch.frombuffer(
            self.shared.buf, dtype=self.type, count=torch.Size(message["rows"]).numel()
        )
        place = place.view(message["rows"])
        rows = place.to(device, copy=True)
        rows = rows if self.layers.packed else rows[None]
        made = self.layers.run(
            message["list"], message["first"], message["end"], rows, held, level
        )
        place.copy_(made.view(message["rows"]))
        del place
        tell("blocks")

    def begin(self):
        self.steps += 1
        if str(self.steps) in os.environ.get("REFERENCE_CRASH", "").split(","):
            self.crash()
        for part in range(PARTS):
            time.sleep(float(os.environ.get("REFERENCE_SECONDS", 0)) / PARTS)
            if select.select([sys.stdin], [], [], 0)[0]:
                assert read_line() == {"do": "cancel"}
                if os.environ.get("REFERENCE_CRASH") == "cancel":
                    self.crash()
                raise Stopped
            tell("progress", done=part + 1, total=PARTS)

    @staticmethod
    def crash():
        print("the reference ends as it was told", file=sys.stderr, flush=True)
        os._exit(3)

    def encode(self, message, values):
        if hasattr(self, "vae"):
            return self.turn(message, values)
        self.use(message["set"])
        rows = values.take(*message["rows"])[None].to(device)
        places = values.take(message["rows"][0], 3).T.to(device)
        places = (
            places[:1] if (places == places[0]).all() else places
        )  # as ComfyUI has them without pictures
        shown, features = None, None
        if "shown" in message:
            shown = torch.zeros(1, rows.shape[1], dtype=torch.bool, device=device)
            shown[0, message["shown"]] = True
            features = [
                values.take(len(message["shown"]), rows.shape[2]).to(device)
                for _ in range(message["features"])
            ]
        states = self.model(
            None,
            embeds=rows,
            intermediate_output=list(message["layers"]),
            final_layer_norm_intermediate=False,
            position_ids=places,
            visual_pos_masks=shown,
            deepstack_embeds=features,
        )[1]
        tell("states", states[0])

    def see(self, message, values):
        frames, height, width = message["shape"]
        if not (height % 32 == width % 32 == 0 and frames in (1, 2)):
            raise ValueError("no picture of whole tokens")
        if os.environ.get("REFERENCE_REFUSES") == "pictures":
            raise ValueError("the reference sees nothing")
        self.use(message["set"])
        pixels = values.take(frames, height, width, 3).round() / 127.5 - 1
        # Tokens of 2 x 2 patches, a picture's one frame as both.
        pixels = pixels.expand(2, height, width, 3)
        down, across = height // 16, width // 16
        cut = pixels.reshape(2, down // 2, 2, 16, across // 2, 2, 16, 3)
        patches = cut.permute(1, 4, 2, 5, 7, 0, 3, 6).reshape(down * across, -1)
        rows, gains = self.tower(patches.to(device), torch.tensor([[1, down, across]]))
        made = torch.stack([rows, *gains])
        tell("seen", made, shape=list(made.shape))

    def turn(self, message, values):
        self.use(message["set"])
        given = values.take(*message["shape"])[None].to(device, self.type)
        made = getattr(self.model, message["do"])(given)[0]
        tell(message["do"], made, shape=list(made.shape))

    decode = turn


class Layers:
    packed = False  # rows without a batch

    def __init__(self, reference):
        self.model, self.type = reference.model, reference.type

    def to(self, tensor):
        return tensor.to(device, self.type)

    def shapes(self, held):
        """Those of the output's rows."""
        return [
            (
                sum(held.stretches[i]["rows"] for i in held.rows_of("output")),
                self.values,
            )
        ]

    def level(self, held, message, values):
        values.end()
        return message["sigma"]

    def enter(self, names, x, held):
        return x

    def run_all(self, names, x, held, level):
        """The blocks of a list, and after each what the ControlNets add there."""
        if not held.nets:
            return self.run(names, 0, None, x, held, level)
        entered = x.clone()
        for index in range(len(getattr(self.model, names))):
            x = self.run(names, index, index + 1, x, held, level)
            for net in held.nets:
                x = self.follow(net, names, index, entered, x, held, level)
        return x

    def cut(self, x, held, *kinds):
        spans = [held.spans[i] for i in held.rows_of(*kinds)]
        return torch.cat([x[..., a:b, :] for a, b in spans], dim=-2)


class Qwen(Layers):
    lists, values = ("transformer_blocks",), 64

    def start(self, held, rows, sigma):
        m = self.model
        embedded = {
            "text": m.txt_in(self.to(held.text)[None])[0],
            "output": m.img_in(self.to(rows[0])),
        }
        if held.given:
            embedded["given"] = torch.cat(
                [m.img_in(self.to(rows)) for rows in held.given]
            )
        return torch.cat(list(held.pieces(embedded)))[None]

    def around(self, held, sigma):
        """What each block takes beside its rows."""
        m, before = self.model, held.spans[-1][0]
        places = held.places.to(device)
        turned = m.pe_embedder(places[None]).transpose(1, 2).contiguous()
        segments = []
        for stretch, (a, b) in zip(held.stretches, held.spans, strict=True):
            assert stretch.get("most") == (None if stretch["of"] == "output" else 0.0)
            seen = (
                torch.ones((b - a, b), dtype=torch.bool, device=device).tril(a)
                if stretch["of"] == "text"
                else None
            )
            segments.append((a, b, seen))
        t = self.time(sigma)
        scale1, gate1, scale2, gate2 = m.modulation(t).chunk(4, dim=-1)
        split = qwen._split_rows
        mod = (
            split(scale1),
            split(gate1.tanh()),
            split(scale2),
            split(gate2.tanh()),
            torch.zeros_like(scale1[:1, None]),
        )
        return mod, turned, qwen.block_causal_attention(segments), before

    def run(self, names, first, end, x, held, sigma):
        around = self.around(held, sigma)
        for block in self.model.transformer_blocks[first:end]:
            x = block(x, *around)
        return x

    def follow(self, control, names, index, entered, x, held, sigma):
        if index not in control.after:
            return x
        at, around = control.after.index(index), self.around(held, sigma)
        if at == 0:
            rows = self.to(control.rows)[None]
            control.stream = control.net.init_stream(entered, rows, around[-1])
        control.stream, added = control.net.step(at, control.stream, *around)
        return x.add_(added, alpha=control.strength)

    def time(self, sigma):
        t = torch.tensor([sigma], device=device)
        t = ((t * 1000).to(self.type) / 1000).to(self.type)
        return self.model.time_text_embed(torch.cat([t, t.new_zeros(1)]), self.type)

    def finish(self, x, held, sigma, message):
        m = self.model
        return [
            -m.proj_out(m.norm_out(x[:, held.spans[-1][0] :], self.time(sigma)[:-1]))
        ]


class ZImage(Layers):
    lists, values = ("noise_refiner", "layers"), 64

    def turned(self, held, *kinds):
        return self.model.rope_embedder(held.places.to(device)[None]).movedim(1, 2)[
            :, slice(*self.part(held, *kinds))
        ]

    def part(self, held, picture):
        """The rows of the prompt or of the picture, with what fills them up."""
        at = held.spans[held.rows_of("output")[0]][0]
        return (at, held.spans[-1][1]) if picture else (0, at)

    def time(self, sigma):
        t = 1.0 - torch.tensor([sigma], device=device)
        return self.model.t_embedder(t * self.model.time_scale, dtype=self.type)

    def start(self, held, rows, sigma):
        m = self.model
        embedded = {
            "text": m.cap_embedder(self.to(held.text)[None])[0],
            "output": m.x_embedder(self.to(rows[0])),
            "pad": lambda name: self.to(getattr(m, name)),
        }
        x = torch.cat(list(held.pieces(embedded)))[None]
        a, b = self.part(held, False)
        self.prompt = x[:, a:b]
        for block in m.context_refiner:
            self.prompt = block(self.prompt, None, self.turned(held, False))
        return x[:, slice(*self.part(held, True))]

    def enter(self, names, x, held):
        return x if names == "noise_refiner" else torch.cat([self.prompt, x], dim=1)

    def run(self, names, first, end, x, held, sigma):
        turned = (
            self.turned(held, True)
            if names == "noise_refiner"
            else torch.cat([self.turned(held, p) for p in (False, True)], 1)
        )
        for block in getattr(self.model, names)[first:end]:
            x = block(x, None, turned, self.time(sigma), timestep_zero_index=None)
        return x

    def follow(self, control, names, index, entered, x, held, sigma):
        net, refines, count = control.net, names == "noise_refiner", len(control.rows)
        first = 0 if refines else held.spans[held.rows_of("output")[0]][0]
        here = slice(first, first + count)
        known = None, self.turned(held, True)[:, :count], self.time(sigma)
        if refines and index == 0:
            embed = net.control_all_x_embedder["2-1"]
            control.stream = embed(self.to(control.rows))[None]
            for layer in () if net.refiner_control else net.control_noise_refiner:
                control.stream = layer(control.stream, *known)
        if refines:
            added, control.stream = net.forward_noise_refiner_block(
                index, control.stream, entered[:, here], *known
            )
        elif index in control.after:
            added, control.stream = net.forward_control_block(
                control.after.index(index), control.stream, entered[:, here], *known
            )
        else:
            added = None
        if added is not None:
            x[:, here] += added * control.strength
        return x

    def finish(self, x, held, sigma, message):
        return [self.cut(self.model.final_layer(x, self.time(sigma)), held, "output")]


class Ideogram(Layers):
    lists, values = ("layers",), 128

    def start(self, held, rows, sigma):
        m = self.model
        embedded = {"output": m.input_proj(self.to(rows[0]))}
        if held.text is not None:
            embedded["text"] = m.llm_cond_proj(
                m.llm_cond_norm(self.to(held.text)[None])
            )[0]
        if held.given:
            embedded["given"] = m.ref_latent_proj(self.to(torch.cat(held.given)))
        x = torch.cat(list(held.pieces(embedded)))[None]
        for indicator, of in (
            (m.embed_image_indicator, "output"),
            (m.reference_latent_indicator, "given"),
        ):
            shown = torch.zeros(x.shape[1], dtype=torch.long, device=device)
            for i in held.rows_of(of):
                shown[slice(*held.spans[i])] = 1
            x = x + indicator(shown, out_dtype=x.dtype)
        return x

    def known(self, sigma):
        m = self.model
        return torch.nn.functional.silu(
            m.adaln_proj(
                m.t_embedding(
                    1.0 - torch.tensor([sigma], device=device), dtype=self.type
                )[:, None]
            )
        )

    def run(self, names, first, end, x, held, sigma):
        m = self.model
        turned = ideogram.precompute_freqs_cis(
            m.head_dim,
            held.places.T.to(device),
            m.rope_theta,
            rope_dims=m.mrope_section,
            interleaved_mrope=True,
            device=device,
        )
        turned = ideogram._split_half_rope_matrix(turned)
        for block in m.layers[first:end]:
            x = block(x, None, turned, self.known(sigma))
        return x

    def finish(self, x, held, sigma, message):
        return [self.model.final_layer(self.cut(x, held, "output"), self.known(sigma))]


class MiniMax(Layers):
    lists, packed = ("blocks",), True

    def shapes(self, held):
        width = {0: 4 * self.model.latents_dim, 2: self.model.audio_latents_dim}
        return [
            (held.stretches[i]["rows"], width[held.stretches[i]["kind"]])
            for i in held.rows_of("output")
        ]

    def level(self, held, message, values):
        """The noise level of every row, and what all levels there are make of the time embedding."""
        own = Values(
            values.take(message["levels"]) if message.get("levels") else values.take(0)
        )
        levels = []
        for stretch in held.stretches:
            level = message["sound_sigma"] if stretch["kind"] == 2 else message["sigma"]
            count = stretch["rows"]
            if stretch["of"] == "output" and message.get("levels"):
                levels.append(own.take(count))
            else:
                levels.append(
                    torch.full((count,), min(level, stretch.get("most", 1.0)))
                )
        times, rows = torch.unique(
            1.0 - torch.cat(levels).double(), return_inverse=True
        )
        known = self.model._time_embedding(times.tolist(), device, self.type)
        kinds = torch.cat([torch.full((s["rows"],), s["kind"]) for s in held.stretches])
        return known, rows.to(device), kinds.to(device)

    def start(self, held, rows, level):
        m, text = self.model, self.to(held.text)
        embedded = {"text": m.token_refiner(m.condition_proj(text))}
        project = {0: m.video_patch_proj, 2: getattr(m, "audio_patch_proj", None)}

        def embed(rows, i):
            return project[held.stretches[i]["kind"]](rows.to(device)).to(self.type)

        embedded["output"] = torch.cat(
            [embed(r, i) for r, i in zip(rows, held.rows_of("output"), strict=True)]
        )
        if held.given:
            embedded["given"] = torch.cat(
                [
                    embed(r, i)
                    for r, i in zip(held.given, held.rows_of("given"), strict=True)
                ]
            )
        return torch.cat(list(held.pieces(embedded)))

    def around(self, x, held, level):
        known, rows, kinds = level
        turned = self.model.rope_freqs(held.places, device)
        turned = minimax.rope_rotation_table(turned, x.dtype)
        return known, [(0, len(x), rows * 3 + kinds)], turned

    def run(self, names, first, end, x, held, level):
        around = self.around(x, held, level)
        for block in self.model.blocks[first:end]:
            x = block(x, *around)
        return x

    def follow(self, control, names, index, entered, x, held, level):
        if index not in control.after:
            return x
        net, at = control.net, control.after.index(index)
        if at == 0:
            # Text and sound go by themselves, and what is given by nothing.
            start = entered.clone()
            for stretch, (a, b) in zip(held.stretches, held.spans, strict=True):
                if stretch["kind"] == 0 and stretch["of"] != "text":
                    rows = control.rows.to(device)
                    if stretch["of"] == "given":
                        rows = rows.new_zeros(b - a, rows.shape[1])
                    start[a:b] = net.control_proj_in(rows).to(x.dtype)
            control.stream = net.control_blocks[0].before_proj(start).add_(entered)
        control.stream, added = net.step(
            at, control.stream, *self.around(x, held, level), {}
        )
        added[level[2] == 2] = 0
        return x.add_(added, alpha=control.strength)

    def finish(self, x, held, level, message):
        final, (known, rows, _), made = self.model.final_layer, level, []
        shift, scale = final.adaln_proj(known)
        for i in held.rows_of("output"):
            a, b = held.spans[i]
            h = final._modulate(x, shift, scale, (a, b, rows[a:b]))
            sound = held.stretches[i]["kind"] == 2
            head = final.audio_out if sound else final.video_out
            share = message.get("sound_heads" if sound else "heads", message["heads"])
            share = torch.tensor(share, dtype=h.dtype, device=device)
            weight, bias = (
                t.to(device, h.dtype).view(len(share), -1, *t.shape[1:])
                for t in (head.weight, head.bias)
            )
            made.append(
                torch.nn.functional.linear(
                    h, torch.einsum("n,noi->oi", share, weight), share @ bias
                )
            )
        return made


@torch.inference_mode()
def main():
    reference = Reference()
    tell(
        "ready",
        protocol=int(os.environ.get("REFERENCE_PROTOCOL", 1)),
        version="0 (the reference)",
    )
    while True:
        message = read_line()
        values = Values(read(message.get("bytes", 0)))
        note(**message)
        if message["do"] == "cancel":  # after the answer to what it was to end
            continue
        try:
            getattr(reference, message["do"])(message, values)
        except Stopped:
            note(stopped=True)
            tell("stopped")
        except Exception as error:
            import traceback

            traceback.print_exc()
            tell("error", message=f"{type(error).__name__}: {error}")


main()
