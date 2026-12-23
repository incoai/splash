"""What a user is told of who computes, and what to do where it is not Splash: the same words
in ComfyUI's log and under the node that loads.
"""

import contextlib
import json
import logging
import os
import re

import safetensors

from . import gguf

UNKNOWN = "Splash does not know it"
FASTER = "Splash Options has 8-bit weights, which are faster"
# How ComfyUI's folders say what a file's weights are rounded to, at the end of its name.
_ROUNDED = re.compile(r"[-_.](?:mx|nv)?(?:fp|int|bf|w)\d\w*(?=\.safetensors$)")


def to_the_terminal():
    """Shows this plugin's own lines where ComfyUI's log on the terminal has warnings alone, as
    `splash comfyui` starts it."""
    root, here = logging.getLogger(), os.path.dirname(__file__)
    consoles = [h for h in root.handlers if type(h) is logging.StreamHandler]
    if any(console.level <= logging.INFO for console in consoles):
        return

    def ours(record):
        told = record.levelno >= logging.WARNING  # by ComfyUI's own
        return not told and os.path.dirname(record.pathname) == here

    console = logging.StreamHandler()
    console.addFilter(ours)
    root.addHandler(console)


def show(node, text):
    """Puts a text under a node, given by its id, in the page that runs the workflow."""
    if node is not None:
        from server import PromptServer

        page = PromptServer.instance
        page.send_progress_text(text, node, page.client_id)
        page.send_sync("splash.said", {"nodeId": node, "text": text}, page.client_id)


def warn(node, title, reason):
    """Says in the log and in a notice that ComfyUI computes, why, and what to do about it. Under
    the node, where there is room for two lines, it says why."""
    notice(node, title, reason)
    show(node, in_short(reason))


def notice(node, title, reason):
    """The same but for the text under the node, where Splash computes the rest."""
    toast(
        node,
        f"ComfyUI computes {title} itself, more slowly: {reason.removesuffix('.')}",
    )


def toast(node, text):
    """Says in the log and in a notice of the page."""
    logging.warning(text)
    if node is not None:
        from server import PromptServer

        page = PromptServer.instance
        page.send_sync("splash.notice", {"text": text}, page.client_id)


@contextlib.contextmanager
def told(node):
    """Has the page say in its own language why a file is not opened, which ComfyUI's window for
    errors has in English alone."""
    try:
        yield
    except gguf.Unreadable as error:
        toast(node, str(error))
        raise


def in_short(reason):
    return f"ComfyUI computes this: {reason.partition('. ')[0]}"


def tell(node, text):
    """Says in the log and under a node."""
    logging.info(text)
    show(node, text)


def not_known(node, model, known):
    kind = type(model).__name__
    warn(node, kind, f"{UNKNOWN}. It knows {', '.join(known)}")


def seconds(count):
    return f"{count:.1f} s" if count >= 10 else f"{count:.2f} s"


def of_node(does, code=None):
    """That a node does what the engine cannot follow; of which pack, if its code says so."""
    pack = f" of {pack}" if (pack := pack_of(code)) else ""
    return f"a node{pack} {does}. Without that node Splash computes it"


def of_option(name, value, default):
    """That an option of ComfyUI's loader is set."""
    return f"{name} is {value}. Set it to {default}, and Splash computes it"


def pack_of(code):
    """The folder in custom_nodes that a function, an object or a class comes from, or None."""
    found = re.search(r"custom_nodes/([^/.]+)", module_of(code))
    return found and found[1]


def module_of(code):
    """The name of the module that a function or a class is written in, or an object's class."""
    names = getattr(getattr(code, "__func__", code), "__globals__", None)
    if names:
        return names["__name__"]
    return (code if isinstance(code, type) else type(code)).__module__


def of_file(path):
    """That the engine does not take a file for what its weights are rounded to, if so."""
    if not path.endswith(".safetensors") or not (kind := _other_kind(path)):
        return None
    name = path.rpartition("/")[2]
    wanted, known = _ROUNDED.subn("_int8_convrot", name)
    which = wanted if known else "its name ends in int8_convrot.safetensors"
    return f"this file's weights are {kind}. Take the int8 one: {which}"


def of_net(path):
    """The same of a ControlNet's file, which there may be in 16 bits alone."""
    kind = _other_kind(path)
    return kind and f"its weights are {kind}. Take one in 16 bits or int8_convrot"


def _other_kind(path):
    """What a file's weights are rounded to, unless it is what the engine takes: 16 or 32 bits, fp8,
    fp4, or int8 behind a rotation, and without one in a table."""
    names = {
        "float8_e5m2": "fp8 of the kind e5m2",
        "int8_tensorwise": "int8 without its rotation",
    }
    with safetensors.safe_open(path, "pt") as file:
        for name in file.keys():
            if name.endswith(".comfy_quant"):
                about = json.loads(bytes(file.get_tensor(name).tolist()))
                kind = about.get("format")
                rotated = about.get("convrot") or "embed" in name
                if kind in ("float8_e4m3fn", "nvfp4"):
                    continue
                if kind == "int8_tensorwise" and rotated:
                    continue
                return names.get(kind, kind)
            if name.endswith(".weight"):
                if file.get_slice(name).get_dtype() == "F8_E5M2":
                    return names["float8_e5m2"]
    return None
