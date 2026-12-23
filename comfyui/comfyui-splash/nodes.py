import os

import folder_paths
import nodes
from comfy_api.latest import ComfyExtension, io

from . import controls, words
from . import prompt as writer
from .model import open_model
from .patcher import SplashPatcher
from .pixels import open_vae
from .text import kind_of, open_clip

# As the Splash app names them.
_ATTENTION = {"Default": None, "8-bit": "int8", "16-bit": "bf16"}
_WEIGHTS = {"As in the file": None, "8-bit, faster": "int8"}
_TYPES = nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0]


def _files(folder):
    """Those of one of ComfyUI's folders of models, and the GGUF files in it, which its own loaders
    do not list. A folder of its own for them would stand in ComfyUI's library of models."""
    listed = folder_paths.get_filename_list(folder)
    for place in folder_paths.get_folder_paths(folder):
        found, _ = folder_paths.recursive_search(place, excluded_dir_names=[".git"])
        listed += [name for name in found if name.lower().endswith(".gguf")]
    return sorted(set(listed))


class SplashModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SplashModelLoader",
            display_name="Load Diffusion Model (Splash)",
            category="model/loaders",
            description="Loads a diffusion model that Splash's engine computes, much faster on a Mac than ComfyUI does. "
            "Takes the place of Load Diffusion Model; the workflow around it stays as it is.",
            search_aliases=["splash", "unet loader", "load diffusion model", "mac"],
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=_files("diffusion_models"),
                ),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        return io.NodeOutput(open_model(path, cls.hidden.unique_id))


class SplashOptions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SplashOptions",
            display_name="Splash Options",
            category="model/patch",
            description="How Splash's engine computes the model, whichever loader it comes from. Without this node it "
            "computes as the model's file asks, with the Neural Engine. Two of them behind one loader compare two ways.",
            search_aliases=[
                "splash",
                "precision",
                "neural engine",
                "ane",
                "sparse attention",
            ],
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "attention_activations",
                    options=list(_ATTENTION),
                    tooltip="What queries, keys and values are rounded to inside the attention: what the model's "
                    "file asks for, 8 bits, or 16, which is slower and more exact.",
                ),
                io.Boolean.Input(
                    "neural_engine",
                    default=True,
                    tooltip="Whether the Neural Engine takes a share of the work, always in 8 bits.",
                ),
                io.Boolean.Input(
                    "sparse_attention",
                    default=False,
                    tooltip="Whether a video of MiniMax-H3 is made sooner, the longer and larger the more, with other "
                    "details: after the first steps each part looks closely at a fifth of the video, and at the rest "
                    "in summary.",
                ),
                io.Combo.Input(
                    "weights",
                    options=list(_WEIGHTS),
                    default="As in the file",
                    optional=True,
                    tooltip="Only for GGUF, fp8 and fp4 files on an M5 or newer: whether their weights are multiplied "
                    "in 16 bits, which keeps what the file holds, or in 8, which is faster and rounds them once more.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        attention_activations,
        neural_engine,
        sparse_attention,
        weights="As in the file",
    ) -> io.NodeOutput:
        model = model.clone()
        model.model_options["transformer_options"]["splash"] = {
            "attention_activations": _ATTENTION[attention_activations],
            "packed_weights": _WEIGHTS[weights],
            "ane": neural_engine,
            "sparse_attention": sparse_attention,
        }
        if not isinstance(model, SplashPatcher):
            words.show(
                cls.hidden.unique_id,
                "This changes nothing: Splash does not compute this model",
            )
        return io.NodeOutput(model)


class SplashCLIPLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SplashCLIPLoader",
            display_name="Load CLIP (Splash)",
            category="model/loaders",
            description="Loads a text encoder that Splash's engine computes. ComfyUI computes text encoders on the CPU "
            "of a Mac. Takes the place of Load CLIP; the workflow around it stays as it is.",
            search_aliases=["splash", "clip loader", "text encoder", "mac"],
            inputs=[
                io.Combo.Input("clip_name", options=_files("text_encoders")),
                io.Combo.Input("type", options=_TYPES, default="qwen_image"),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, clip_name, type) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        embeddings = folder_paths.get_folder_paths("embeddings")
        return io.NodeOutput(
            open_clip(path, kind_of(type), embeddings, cls.hidden.unique_id)
        )


class SplashVAELoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SplashVAELoader",
            display_name="Load VAE (Splash)",
            category="model/loaders",
            description="Loads a VAE that Splash's engine computes. Takes the place of Load VAE; the workflow around it "
            "stays as it is.",
            search_aliases=["splash", "vae loader", "mac"],
            inputs=[
                io.Combo.Input(
                    "vae_name", options=nodes.VAELoader.vae_list(nodes.VAELoader)
                )
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[io.Vae.Output()],
        )

    @classmethod
    def execute(cls, vae_name) -> io.NodeOutput:
        return io.NodeOutput(
            open_vae(
                vae_name,
                folder_paths.get_full_path("vae", vae_name),
                cls.hidden.unique_id,
            )
        )


class SplashFullerPrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SplashFullerPrompt",
            display_name="Fuller Prompt (Splash)",
            category="model/conditioning",
            description="Has the chat model that runs in Splash write a prompt out in full, by the texts that MiniMax "
            "and Ideogram publish for it. Start a chat model in the Splash app or by `splash serve` first. The model "
            "that the prompt is for has to be installed in Splash too.",
            search_aliases=["splash", "rewrite", "enhance prompt", "magic prompt"],
            inputs=[
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Combo.Input("model", options=list(writer.MODELS)),
                io.Int.Input(
                    "width",
                    default=0,
                    min=0,
                    max=16384,
                    step=32,
                    tooltip="Of what the prompt is for. 0: as the model has it by itself, and a picture in the shape "
                    "that the chat model finds right.",
                ),
                io.Int.Input("height", default=0, min=0, max=16384, step=32),
                io.Float.Input(
                    "seconds",
                    default=5.0,
                    min=1.0,
                    max=15.0,
                    step=0.5,
                    tooltip="How long a video is to be.",
                ),
                io.Int.Input(
                    "port",
                    default=8000,
                    min=1,
                    max=65535,
                    tooltip="Where Splash's chat model answers.",
                    advanced=True,
                ),
                io.Image.Input(
                    "first_frame", optional=True, tooltip="A video's, if it is given."
                ),
                io.Image.Input("last_frame", optional=True),
                io.Autogrow.Input(
                    "images",
                    optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        io.Image.Input("image"), prefix="image_", min=0, max=16
                    ),
                    tooltip="The pictures to edit or to make a video from, in the order in which the prompt calls "
                    "them.",
                ),
            ],
            outputs=[
                io.String.Output(display_name="prompt"),
                io.String.Output(
                    display_name="shape",
                    tooltip="That of the picture that the prompt is written for, as 3:2. Empty for a video.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        prompt,
        model,
        width,
        height,
        seconds,
        port,
        first_frame=None,
        last_frame=None,
        images=None,
    ) -> io.NodeOutput:
        frames = {"--first-frame": first_frame, "--last-frame": last_frame}
        given = list((images or {}).values())
        return io.NodeOutput(
            *writer.write_out(
                prompt, model, (width, height), seconds, frames, given, port
            )
        )


class SplashExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            SplashModelLoader,
            SplashCLIPLoader,
            SplashVAELoader,
            SplashOptions,
            SplashFullerPrompt,
        ]


async def comfy_entrypoint():
    if "SPLASH_PLUGIN" in os.environ:  # Splash has opened this ComfyUI
        from . import downloads

        words.to_the_terminal()
        downloads.offer()
    if os.environ.get("SPLASH_STOCK_LOADERS") == "1":
        from server import PromptServer

        from . import stock

        stock.replace_loaders()
        PromptServer.instance.add_on_prompt_handler(stock.replace_gguf_loaders)
    controls.know_files()
    return SplashExtension()
