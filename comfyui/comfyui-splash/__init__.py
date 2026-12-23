"""Nodes for ComfyUI whose diffusion models Splash's engine computes, on a Mac."""

import logging
import os

_here = os.path.dirname(os.path.realpath(__file__))
# Which copy of this folder is to give the nodes, where a ComfyUI has two.
_chosen = os.path.realpath(os.environ.get("SPLASH_PLUGIN") or _here)

if _here == _chosen:
    from .nodes import comfy_entrypoint

    __all__ = ["comfy_entrypoint"]
    WEB_DIRECTORY = "web"
else:
    logging.info("Splash's nodes are those of %s, not of %s", _chosen, _here)
    NODE_CLASS_MAPPINGS = {}
