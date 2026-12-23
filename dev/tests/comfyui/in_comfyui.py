"""What a workflow does not show: what is loaded and asked for again, stopping, progress, a
crash, memory, and what remains of an engine.

    COMFYUI/.venv/bin/python dev/tests/comfyui/in_comfyui.py COMFYUI [NAME ...]

survey.py runs ComfyUI's nodes and compares what they make.
"""

import asyncio
import functools
import gc
import importlib
import json
import os
import random
import re
import shutil
import signal
import struct
import sys
import tempfile
import time
import traceback
import types
import zlib
from pathlib import Path
from unittest import mock

import aiohttp
import survey
from safetensors.torch import load_file, save_file

import server
from server import HERE, PLUGIN, URL, ComfyUI, ask, node


def graph(change=lambda g: None, splash=True, model="qwen", **more):
    made = survey.Graph(model, splash)
    vars(made).update(more)
    change(made)
    return made.finish()


def said(lines):
    return [line["do"] for line in lines if "do" in line]


def test_another_seed_loads_and_holds_nothing_again(comfy):
    comfy.latents(graph())
    assert said(comfy.new_lines()) == ["load", "weights", "hold"] + 3 * ["step"]
    comfy.latents(graph(noise=8))
    lines = comfy.new_lines()
    assert said(lines) == 3 * ["step"]
    assert [round(line["sigma"], 4) for line in lines] == [1.0, 0.8, 0.45]
    assert [round(level, 4) for level in lines[0]["schedule"]] == [1.0, 0.8, 0.45, 0.0]


def test_guidance_and_sizes_hold_what_is_new(comfy):
    comfy.latents(graph())
    comfy.new_lines()
    comfy.latents(graph(cfg=3.0))
    assert said(comfy.new_lines()).count("hold") == 1  # the negative prompt
    comfy.latents(graph(shape=[1, 64, 8, 8]))
    lines = comfy.new_lines()
    assert said(lines) == ["hold"] + 3 * ["step"]
    # Two runs later nothing wants the first ones.
    comfy.latents(graph(shape=[1, 64, 6, 6]))
    comfy.latents(graph(shape=[1, 64, 6, 8]))
    assert "drop" in said(comfy.new_lines())


def test_a_lora_goes_once_whatever_its_strength(comfy):
    def with_lora(strength):
        return graph(lambda g: g.lora("plain", strength))

    comfy.latents(with_lora(0.8))
    lines = comfy.new_lines()
    assert (
        len([line for line in lines if "taken" in line]) == 1
        and said(lines).count("load") <= 1
    )
    comfy.latents(with_lora(0.5))
    lines = comfy.new_lines()
    assert not [line for line in lines if "taken" in line]
    assert [do for do in said(lines) if do != "drop"] == ["weights", "hold"] + 3 * [
        "step"
    ]
    comfy.latents(graph())
    assert (
        next(line for line in comfy.new_lines() if line.get("do") == "weights")[
            "updates"
        ]
        == []
    )


def bypassed(g, strength=0.8):
    """By a LoRA with an update for a layer before the blocks, where ComfyUI's hook goes in."""
    g.lora("plain", strength, "LoraLoaderBypassModelOnly")


def test_a_bypass_lora_leaves_the_runs_after_it_to_the_engine(comfy):
    def controlled(g):
        bypassed(g)
        survey.control(g)

    for change, seed in (
        (bypassed, 1),
        (bypassed, 2),
        (lambda g: bypassed(g, 0.5), 2),
        (lambda g: None, 2),
        (lambda g: None, 3),
        (controlled, 3),
        (controlled, 4),
    ):
        comfy.new_lines()
        comfy.latents(graph(change, noise=seed))
        lines, log = comfy.new_lines(), comfy.new_log()
        assert said(lines).count("step") == 3, (seed, said(lines), log)


def test_a_bypass_lora_goes_once_whatever_its_strength(comfy):
    """On the GPU, to which ComfyUI's hooks move the matrices of the layers around the blocks."""
    for strength, times in ((0.8, 1), (0.8, 0), (0.5, 0)):
        comfy.new_lines()
        comfy.latents(graph(lambda g, strength=strength: bypassed(g, strength)))
        lines = comfy.new_lines()
        assert len([line for line in lines if "taken" in line]) == times, strength


def test_the_hooks_of_one_model_are_no_others_code(comfy):
    """Of two samplers in a workflow, whose MODELs are of one file."""
    g = survey.Graph("qwen", True)
    plain = g.last
    bypassed(g)
    g.finish()
    g.last, g.guider = plain, None
    survey.control(g)
    comfy.new_lines(), comfy.new_log()
    comfy.run(g.finish())
    assert said(comfy.new_lines()).count("step") == 6
    assert "QwenImage21FunControl" not in comfy.new_log()  # it stays with the engine


def test_a_controlnet_goes_once_and_its_picture_is_encoded_once(comfy):
    def controlled(seed=7, **more):
        return graph(lambda g: survey.control(g, **more), noise=seed)

    for seed in (5, 6, 7):  # by then the engine has none of the tests before
        comfy.latents(graph(noise=seed))
    comfy.new_lines(), comfy.new_log()
    comfy.latents(controlled())
    lines, log = comfy.new_lines(), comfy.new_log()
    told = [do for do in said(lines) if do != "drop"]  # of the tests before
    assert told == ["control", "hold"] + 3 * ["step"], said(lines)
    assert log.count("The tests' VAE encodes") == 1
    # ComfyUI loads nothing of it.
    assert "QwenImage21FunControl" not in log, log
    (about,) = next(line for line in lines if line["do"] == "hold")["controls"]
    assert about["after"] == [0, 2] and about["rows"] == [192, 129]
    comfy.latents(controlled(8))
    assert said(comfy.new_lines()) == 3 * ["step"]
    assert "The tests' VAE encodes" not in comfy.new_log()
    comfy.latents(controlled(end_percent=0.3))
    held = [line for line in comfy.new_lines() if line.get("do") == "hold"]
    assert len(held) <= 1  # the sequence without it, unless that was there
    for seed in (1, 2):
        comfy.latents(graph(noise=seed))
    lines = comfy.new_lines()
    assert {"do": "drop", "name": about["control"]}.items() <= next(
        line
        for line in lines
        if line.get("do") == "drop" and line["name"] == about["control"]
    ).items()


def test_a_controlnet_that_the_engine_refuses_goes_by_hand_over(comfy):
    made, log = comfy.latents(graph(survey.control))["0"], comfy.new_log()
    assert "ComfyUI computes the ControlNet of Qwen-Image-2.1 itself" in log
    assert "QwenImage21FunControl" in log  # whose weights ComfyUI loads for that
    assert said(comfy.new_lines()).count("control") == 1  # it is not asked again
    comfy.latents(graph(survey.control, noise=8))
    assert "control" not in said(comfy.new_lines())
    wanted = comfy.latents(graph(survey.control, splash=False))["0"]
    assert (made - wanted).abs().max() == 0


def test_a_controlnet_is_known_by_the_file_that_was_loaded(comfy):
    """And not by its weights, of which another file may have the same."""
    folder = comfy.base / "models/model_patches"
    net = load_file(folder / "qwen.safetensors")
    changed = {k: 3 * v if "after_proj" in k else v for k, v in net.items()}
    names = "a-relative.safetensors", "qwen.safetensors"
    save_file(changed, folder / names[0])
    try:
        for name in names:
            comfy.new_lines()
            mine, wanted = (
                comfy.latents(graph(survey.control, net=name, splash=splash))["0"]
                for splash in (True, False)
            )
            lines = comfy.new_lines()
            told = [line["model"] for line in lines if line.get("do") == "control"]
            assert [os.path.basename(path) for path in told] == [name]
            assert (mine - wanted).abs().max() < 1e-4
    finally:
        (folder / names[0]).unlink()


def test_a_size_that_the_engine_refuses_leaves_its_controlnet_as_it_is(comfy):
    def controlled(seed, *size):
        return graph(survey.control, noise=seed, shape=[1, 64, *size])

    comfy.latents(controlled(1, 12, 16))
    comfy.new_log()
    comfy.latents(controlled(2, 24, 32))
    log = comfy.new_log()
    assert "it needs 40 GB of memory" in log
    # For the rest of the run, and not at each of its steps anew.
    assert log.count("ComfyUI computes Qwen-Image-2.1 itself") == 1, log
    assert "Splash computed" not in log
    comfy.new_lines()
    comfy.latents(controlled(3, 12, 16))
    assert said(comfy.new_lines()).count("step") == 3
    assert "more slowly" not in comfy.new_log()


def test_of_two_controlnets_the_refused_one_alone_stays_with_comfyui(comfy):
    folder = comfy.base / "models/model_patches"
    shutil.copy(folder / "qwen.safetensors", folder / "refused.safetensors")

    def both(g):
        survey.control(g)
        g.net = "refused.safetensors"
        survey.control(g)

    try:
        for seed in (1, 2):
            comfy.new_lines(), comfy.new_log()
            comfy.latents(graph(both, noise=seed))
            assert "step" not in said(comfy.new_lines())
            log = comfy.new_log()
            assert log.count("ComfyUI computes the ControlNet of") == 1  # in each run
        comfy.new_lines()
        comfy.latents(graph(survey.control))
        assert said(comfy.new_lines()).count("step") == 3
    finally:
        (folder / "refused.safetensors").unlink()


def loaded_after_all(comfy, how):
    """On the GPU, where it fails with weights that are not there."""

    def change(g):
        survey.control(g)
        g.patch("SplashTestPatch", how=how)

    comfy.latents(graph(change))
    assert "QwenImage21FunControl" in comfy.new_log()


def test_a_controlnet_is_loaded_once_comfyui_computes_the_model(comfy):
    loaded_after_all(comfy, "hooks a layer in the middle of a run")


def test_a_controlnet_is_loaded_where_a_patch_comes_with_the_call(comfy):
    loaded_after_all(comfy, "puts a patch between the blocks as the model is called")


def test_each_block_runs_at_its_own_places(comfy):
    """Also where these come to lie in memory where another block's were."""
    how = "gives each block places of its own, and looks at the rows"
    levels = ", ".join(str(1 - step / 60) for step in range(61))
    comfy.latents(graph(lambda g: g.patch("SplashTestPatch", how=how), levels=levels))
    runs = [line for line in comfy.new_lines() if line.get("do") == "blocks"]
    held = {(run["first"], run["held"]) for run in runs}
    assert len(held) == len({name for _, name in held}) == 4, held


def test_a_refused_controlnet_costs_nothing_outside_its_steps(comfy):
    def change(g):
        survey.control(g, end_percent=0.3)

    made, wanted = (
        comfy.latents(graph(change, splash, "z"))["0"] for splash in (True, False)
    )
    lines = comfy.new_lines()
    assert said(lines).count("step") == 2, said(lines)  # the first goes by hand-over
    assert (made - wanted).abs().max() < 1e-4 * wanted.abs().max()


def test_changed_weights_are_computed_once_and_not_on_the_disk(comfy):
    def both(strength, seed):
        return graph(
            lambda g: (g.lora("lokr", 0.7), g.lora("plain", strength)), noise=seed
        )

    comfy.latents(both(0.8, 7))
    assert (
        len([line for line in comfy.new_lines() if "taken" in line]) == 3
    )  # two weights by LoKr, and the LoRA
    comfy.latents(both(0.8, 8))
    assert said(comfy.new_lines()) == 3 * ["step"]
    assert not list((comfy.base / "temp").rglob("*.safetensors"))


def test_changed_weights_outlive_the_model_that_first_had_them(comfy):
    def shifted(shift, seed):
        return graph(
            lambda g: (
                g.lora("lokr", 0.7),
                g.patch("ModelSamplingAuraFlow", shift=shift),
            ),
            noise=seed,
        )

    comfy.latents(shifted(3.0, 7))
    comfy.latents(shifted(4.0, 7))  # the first MODEL is gone, and its weights serve
    engine = comfy.new_lines()[-1]["engine"]
    ask("/free", {"unload_models": True})
    gone(engine)
    comfy.latents(shifted(4.0, 8))
    lines = comfy.new_lines()
    assert said(lines) == ["load", "weights", "hold"] + 3 * ["step"]
    assert len([line for line in lines if "taken" in line]) == 2


async def watched(prompt, seen):
    """Runs a graph, and gives `seen` each event that ComfyUI's page gets, and each text for a
    node, until it is over."""
    async with (
        aiohttp.ClientSession() as session,
        session.ws_connect(f"{URL}/ws?clientId=test") as socket,
    ):
        asked = ask("/prompt", {"prompt": prompt, "client_id": "test"})["prompt_id"]
        async for message in socket:
            if message.type == aiohttp.WSMsgType.BINARY:
                kind, length = struct.unpack(">II", message.data[:8])
                if kind == 3:  # BinaryEventTypes.TEXT
                    node, text = (
                        message.data[8 : 8 + length],
                        message.data[8 + length :],
                    )
                    seen("text", {"node": node.decode(), "text": text.decode()})
                continue
            event = json.loads(message.data)
            seen(event["type"], event["data"])
            if event["type"] in (
                "execution_interrupted",
                "execution_success",
                "execution_error",
            ):
                return asked


def stopped_in_a_step(comfy):
    """A run that is stopped after more than half: its id, the bar's shares, and how long the
    stop took."""
    shares, times = [], {}

    def seen(kind, about):
        if kind == "progress":
            shares.append(about["value"] / about["max"])
            if shares[-1] > 0.6 and "asked" not in times:
                ask("/interrupt", {})
                times["asked"] = time.time()
        if kind.startswith("execution_"):
            times[kind] = time.time()

    prompt = graph(levels="1.0, 0.5, 0")
    asked = asyncio.run(asyncio.wait_for(watched(prompt, seen), 60))
    assert "execution_interrupted" in times, times
    comfy.wait(asked)
    return shares, times["execution_interrupted"] - times["asked"]


def test_a_step_is_stopped_and_tells_how_far_it_is(comfy):
    comfy.new_lines()
    shares, seconds = stopped_in_a_step(comfy)
    assert shares == sorted(shares) and len([s for s in shares if s < 0.5]) > 2, shares
    print(
        f"  stopped {seconds * 1000:.0f} ms after it was asked to, in blocks of 94 ms"
    )
    lines = comfy.new_lines()
    assert [line for line in lines if "stopped" in line] and said(lines).count(
        "step"
    ) == 2
    comfy.latents(graph(levels="1.0, 0"))
    assert said(comfy.new_lines()) == ["step"]  # by the same engine, which kept all


def test_a_stop_holds_though_the_engine_ends_of_it(comfy):
    stopped_in_a_step(comfy)
    assert len({line["engine"] for line in comfy.new_lines()}) == 1
    assert "Starting it again" not in comfy.log()


def texts_of(prompt, notices=None):
    """What a run says under its loader."""
    said = []

    def seen(kind, about):
        if kind == "text":
            said.append(about)
        if kind == "splash.notice":
            notices.append(about["text"])

    asyncio.run(asyncio.wait_for(watched(prompt, seen), 60))
    assert {each["node"] for each in said} == {"0"}, said
    return [each["text"] for each in said]


def test_the_loader_says_who_computes(comfy):
    notices = []

    def texts(change=lambda g: None, model="qwen"):
        return texts_of(graph(change, model=model), notices)

    first, *steps, last = texts()
    assert first == "Splash loads Qwen-Image-2.1", first
    assert [text.partition(",")[0] for text in steps] == [
        f"Splash computes: step {step} of 3" for step in (1, 2, 3)
    ]
    assert steps[2].endswith(" s a step")
    assert last.startswith("Splash computed 3 steps, ") and last.endswith(" s a step")
    assert last in comfy.log()
    # Levels that MiniMax-H3 gives back a little higher.
    fast = "1, 0.947368421, 0.857142857, 0.666666667, 0"
    first, *steps, last = texts(lambda g: setattr(g, "levels", fast), "h3")
    assert [text.partition(",")[0] for text in steps] == [
        f"Splash computes: step {step} of 4" for step in (1, 2, 3, 4)
    ], steps
    assert last.startswith("Splash computed 4 steps, "), last
    how, comfy.read = "changes queries and keys", len(comfy.log())
    why = "a node of splash-tests changes the queries, keys and values of its attention"
    short = f"ComfyUI computes this: {why}"
    assert texts(lambda g: g.patch("SplashTestPatch", how=how))[-1] == short
    (notice,) = notices
    assert notice == (
        f"ComfyUI computes Qwen-Image-2.1 itself, more slowly: {why}. Without that node Splash computes it"
    )
    assert notice in comfy.new_log()
    # And where the engine is not even asked.
    how = "computes with code of its own the model"
    short = "ComfyUI computes this: a node computes it with code of its own"
    assert texts(lambda g: g.patch("SplashTestPatch", how=how))[-1] == short
    assert len(notices) == 2


def test_a_reason_that_lay_in_a_run_goes_with_it(comfy):
    def references(g):
        g.values(reference_latents=[{"random": [1, 16, 16, 16], "seed": 3}])

    comfy.latents(graph(references, model="z"))
    assert "the workflow gives the model `ref_latents`" in comfy.new_log()
    comfy.new_lines()
    comfy.latents(graph(model="z", noise=8))
    assert "more slowly" not in comfy.new_log()
    assert said(comfy.new_lines()) == ["load", "weights", "hold"] + 3 * ["step"]


def test_an_engine_that_ends_is_started_again(comfy):
    ends_once(comfy, lambda g: None, "step", 3)


def test_an_engine_that_ends_with_a_controlnet_is_started_again(comfy):
    ends_once(comfy, survey.control, "step", 3)


def test_an_engine_that_ends_twice_with_a_controlnet_leaves_it_to_comfyui(comfy):
    """On the GPU, where that needs the weights of both."""
    wanted = comfy.latents(graph(survey.control, splash=False))["0"]
    ask("/free", {"unload_models": True, "free_memory": True})
    comfy.new_lines(), comfy.new_log()
    made = comfy.latents(graph(survey.control))["0"]
    lines, log = comfy.new_lines(), comfy.new_log()
    assert len({line["engine"] for line in lines}) == 2
    assert said(lines).count("step") == 3  # one, and the next one twice
    assert "ComfyUI computes Qwen-Image-2.1 itself" in log
    assert "QwenImage21FunControl" in log
    assert (made - wanted).abs().max() < 0.02 * wanted.abs().max()


def test_an_engine_that_ends_between_patches_is_started_again(comfy):
    how = "replaces a block and scales what it makes"
    ends_once(comfy, lambda g: g.patch("SplashTestPatch", how=how), "blocks", 6)


def ends_once(comfy, change, do, count):
    wanted = comfy.latents(graph(change, splash=False))["0"]
    # Whole steps with a ControlNet add up in another order than ComfyUI does.
    apart = (comfy.latents(graph(change))["0"] - wanted).abs().max()
    assert apart < 1e-4, apart
    lines = comfy.new_lines()
    assert len({line["engine"] for line in lines}) == 2
    # The one in which it ended came again.
    assert said(lines).count(do) == count + 1, said(lines)
    log = comfy.log()
    assert "ended with status 3" in log and "the reference ends as it was told" in log


def as_comfyui_does(comfy, why, change=lambda g: None):
    wanted = comfy.latents(graph(change, splash=False))["0"]
    comfy.read = len(comfy.log())
    assert (comfy.latents(graph(change))["0"] - wanted).abs().max() == 0
    assert why in comfy.new_log()
    return wanted


def test_an_engine_of_another_version_leaves_it_to_comfyui(comfy):
    as_comfyui_does(
        comfy,
        "speaks version 2 of the protocol and the plugin version 1: update the plugin",
    )


def test_an_engine_that_cannot_leaves_it_to_comfyui(comfy):
    as_comfyui_does(comfy, "more slowly: ValueError: the reference refuses the model")


def test_without_splash_comfyui_does_it(comfy):
    why = "there is no Splash here that can. Install the Splash app or update it"
    plain = as_comfyui_does(comfy, why)
    # In the type that a node chooses for it.
    in_16_bits = as_comfyui_does(
        comfy, why, lambda g: g.patch("ModelComputeDtype", dtype="bf16")
    )
    assert (plain - in_16_bits).abs().max() > 0


def test_of_two_copies_the_chosen_one_gives_the_nodes(comfy):
    assert "SplashModelLoader" not in ask("/object_info")
    assert "Splash's nodes are those of /nowhere, not of " in comfy.log()
    assert "IMPORT FAILED" not in comfy.log()


def test_the_engine_ends_with_what_needs_it(comfy):
    comfy.latents(graph())
    first = comfy.new_lines()[0]["engine"]
    ask("/free", {"unload_models": True})
    gone(first)
    comfy.latents(graph(noise=3))
    second = comfy.new_lines()[0]["engine"]
    comfy.process.send_signal(signal.SIGKILL)  # no chance to say good-bye
    gone(second)


def test_a_model_that_needed_comfyui_does_not_try_the_engine_again(comfy):
    def patched(seed):
        return graph(
            lambda g: g.patch(
                "SplashTestPatch", how="turns the rows of a block as no places do"
            ),
            noise=seed,
        )

    comfy.latents(patched(1))
    comfy.new_lines()
    comfy.latents(patched(2))
    assert said(comfy.new_lines()) == []
    comfy.latents(graph())  # and another MODEL of the same file does
    assert said(comfy.new_lines()) == ["load", "weights", "hold"] + 3 * ["step"]


def test_memory_by_the_patcher_itself(running):
    """In this process: what ComfyUI's memory management does to a model."""
    import comfy.model_management as management
    import torch

    mine, cpu = opened(running), torch.device("cpu")
    before = {name: value for name, value in mine.model.named_parameters()}
    management.load_models_gpu([mine])
    mine.pre_run()
    process = mine.link.engine.process
    assert mine.partially_unload(cpu, 1 << 30) == 0  # what the reference frees
    mine.detach(unpatch_all=False)  # another clone takes its place
    assert process.poll() is None
    mine.detach()
    assert process.poll() == 0
    # ComfyUI's own way has all weights loaded, and leaves the mapped file's in their place.
    management.load_models_gpu([mine])
    mine.let_comfyui(plugin("link").NeedsComfyUI("a test wants it"))
    assert (
        mine.link.whole and mine.model.model_loaded_weight_memory == mine.model_size()
    )
    mine.detach()
    after = dict(mine.model.named_parameters())
    assert not mine.link.whole and all(
        after[n].data_ptr() == p.data_ptr() for n, p in before.items()
    )
    mine = opened(running)
    management.load_models_gpu([mine])
    mine.pre_run()
    process = mine.link.engine.process
    mine.cleanup()
    del mine
    gc.collect()
    assert process.poll() == 0


def test_code_in_layers_is_seen_where_nothing_is_loaded(running):
    """With little memory free ComfyUI has a loaded model's clone give some back, and loads nothing."""
    import comfy.model_management as management
    import torch
    from comfy.patcher_extension import PatcherInjection

    mine = opened(running)
    management.load_models_gpu([mine])
    mine.pre_run()
    mine.cleanup()
    other = mine.clone()
    other.set_injections("test", [PatcherInjection(lambda _: None, lambda _: None)])
    other.partially_load(torch.device("cpu"), -1)
    assert other.link.running and not other.link.whole
    other.pre_run()
    assert "puts code of its own into its layers" in other.link.whole
    other.cleanup()
    other.detach()


def test_a_prompt_that_nobody_looks_at_is_not_computed(comfy):
    def prompts(cfg):
        def change(g):
            g.nodes["clip"] = node(
                "SplashCLIPLoader", clip_name="qwen3-4b.safetensors", type="lumina2"
            )
            g.yes, g.no = (
                g.add("CLIPTextEncode", clip=["clip", 0], text=text)
                for text in ("1 2 3!", "4 5!")
            )
            g.cfg = cfg

        return graph(change, model="z")

    comfy.new_lines(), comfy.new_log()
    comfy.latents(prompts(1.0))  # without CFG
    assert said(comfy.new_lines()).count("encode") == 1
    comfy.latents(graph())  # ComfyUI's cache looks at what the run before left
    assert "Traceback" not in comfy.new_log()
    assert "encode" not in said(comfy.new_lines())
    comfy.latents(prompts(2.0))
    assert (
        said(comfy.new_lines()).count("encode") == 2
    )  # both, as the cache let go of them
    comfy.latents(prompts(3.0))
    assert "encode" not in said(comfy.new_lines())


def test_a_text_encoder_is_let_go_of_before_anybody_looks(running):
    """In this process: what is asked for is computed as it was asked for, and its weights stay in
    the mapped file."""
    import comfy.model_management as management
    import comfy.sd
    import comfy.utils
    import torch

    opened(running)
    text = plugin("text")
    models, kind = running.base / "models", comfy.sd.CLIPType.LUMINA2
    path = str(models / "text_encoders/qwen3-4b.safetensors")
    lora = comfy.utils.load_torch_file(str(models / "loras/text-plain.safetensors"))
    mine = text.open_clip(path, kind, [])
    before = {n: p.data_ptr() for n, p in mine.cond_stage_model.named_parameters()}

    def states(clip):  # of words that are not all zero in the tiny file
        return clip.encode_from_tokens_scheduled(clip.tokenize("1 2 3!"))[0][0]

    with torch.no_grad():
        changed = comfy.sd.load_lora_for_models(None, mine, lora, 0, 0.8)[1]
        plain, other = states(mine), states(changed)
        link = mine.patcher.link
        process = link.engine.process
        assert not plain.made and not other.made and not link.sets
        management.unload_all_models()
        assert process.poll() == 0
        plain, other = plain.clone(), other.clone()
        assert not link.running
        theirs = comfy.sd.load_clip([path], [], kind, disable_dynamic=True)
        with_lora = comfy.sd.load_lora_for_models(None, theirs, lora, 0, 0.8)[1]
        for made, wanted in ((plain, states(theirs)), (other, states(with_lora))):
            assert (made - wanted).norm() < 2e-3 * wanted.norm()
        assert not torch.equal(plain, other)
    # ComfyUI's own way has all weights loaded, and leaves the mapped file's in their place.
    management.load_models_gpu([mine.patcher])
    mine.patcher.let_comfyui(plugin("link").NeedsComfyUI("a test"))
    mine.patcher.detach()
    after = {n: p.data_ptr() for n, p in mine.cond_stage_model.named_parameters()}
    assert after == before


def seeing(running):
    """The CLIP of a Qwen3-VL opened by the plugin, ComfyUI's own of the same file, and a function
    that gives of a CLIP and a prompt the rows of each picture, as they go into the first layer and
    what they gain after the next ones, and where they lie."""
    import comfy.model_management as management
    import comfy.sd
    import torch

    opened(running)
    text, kind = plugin("text"), comfy.sd.CLIPType
    path = str(running.base / "models/text_encoders/qwen3vl-8b.safetensors")
    mine = text.open_clip(path, kind.QWEN_IMAGE, [])
    theirs = comfy.sd.load_clip([path], [], kind.QWEN_IMAGE, disable_dynamic=True)

    @torch.no_grad()
    def rows(clip, words, *pictures):
        management.load_models_gpu([clip.patcher])
        tokens = clip.tokenize(words, images=list(pictures))["qwen3vl_8b"]
        encoder = clip.cond_stage_model.qwen3vl_8b
        made, *_, about = encoder.process_tokens([[t[0] for t in tokens[0]]], "cpu")
        spans = [(each["index"], each["size"]) for each in about]
        shown = [
            [made[0, first : first + count], *each["extra"]["deepstack"]]
            for (first, count), each in zip(spans, about, strict=True)
        ]
        return shown, spans

    return mine, theirs, rows


def picture(height, width, seed):
    import torch

    random_ = torch.Generator().manual_seed(seed)
    return torch.randint(256, (1, height, width, 3), generator=random_) / 255


def alike(made, wanted):
    """Of one picture: its rows and what they gain."""
    import torch

    for mine, theirs in zip(made, wanted, strict=True):
        assert mine.shape == theirs.shape and mine.dtype == torch.float32
        off = float((mine - theirs).norm() / theirs.norm())
        assert off < 0.01, f"{off:.3f} apart"


def heard(journal, at=0):
    return said(map(json.loads, journal.read_text().splitlines()[at:]))


def test_pictures_are_seen_once_and_kept_for_the_next_prompts(running):
    import comfy.model_management as management
    import torch
    from comfy.text_encoders.minimax import process_video_block

    mine, theirs, rows = seeing(running)
    first, other = picture(64, 96, 1), picture(64, 64, 2)
    with mock.patch.dict(os.environ, REFERENCE_JOURNAL=str(running.base / "seen")):
        journal = running.base / "seen"
        journal.touch()
        # Two in one prompt, of other sizes.
        made, places = rows(mine, "make it snow", first, other)
        wanted, places_ = rows(theirs, "make it snow", first, other)
        for one in 0, 1:
            alike(made[one], wanted[one])
        assert places == places_ and [size for _, size in places] == [6, 4], places
        assert heard(journal) == ["load", "weights", "see", "see"]
        # Another prompt, and the negative one, with the same.
        again, _ = rows(mine, "make it rain", other, first)
        for one in 0, 1:
            assert all(map(torch.equal, again[one], made[1 - one]))
        assert heard(journal) == ["load", "weights", "see", "see"]
        # Two frames of a video.
        towers = [
            c.cond_stage_model.qwen3vl_8b.transformer.visual for c in (mine, theirs)
        ]
        clip = torch.cat([picture(64, 64, 3), picture(64, 64, 4)])
        with torch.no_grad():
            seen, wanted = (tower(*process_video_block(clip)) for tower in towers)
        alike([seen[0], *seen[1]], [wanted[0], *wanted[1]])
        assert heard(journal)[4:] == ["see"]
        # They go first where ComfyUI asks for memory.
        link = mine.patcher.link
        assert mine.patcher.partially_unload(torch.device("cpu"), 1) > 0
        assert len(link.pictures) == 2 and link.running
        management.unload_all_models()
        assert not link.pictures and not link.running


def test_of_more_pictures_than_fit_some_are_kept(running):
    mine, _, rows = seeing(running)
    mine_, link = plugin("text"), mine.patcher.link
    shown = [picture(64, 64, seed) for seed in range(4)]
    with mock.patch.dict(os.environ, REFERENCE_JOURNAL=str(running.base / "many")):
        journal = running.base / "many"
        journal.touch()

        def seen(words, *pictures):
            before = len(journal.read_text().splitlines())
            rows(mine, words, *pictures)
            link.shown = set()  # as the layers do, which come next
            return heard(journal, before).count("see")

        assert seen("make it snow", shown[0]) == 1
        (one,) = link.pictures.values()
        with mock.patch.object(mine_, "KEPT", 2 * one.nbytes):
            assert (
                seen("make it rain", *shown[1:]) == 3
            )  # which takes the place of the first
            assert seen("", *shown[1:]) == seen("make it snow", *shown[1:]) == 1
        with mock.patch.object(mine_, "KEPT", 1):
            assert seen("make it snow", shown[0]) == 1
            assert seen("make it rain", shown[0]) == 0  # alone, though it is larger


def test_a_tower_that_a_node_changes_stays_comfyuis(running):
    import torch

    mine, theirs, rows = seeing(running)
    shown, name = picture(64, 96, 1), "qwen3vl_8b.transformer.visual.merger.norm.bias"
    ((plain, *_),), _ = rows(theirs, "make it snow", shown)
    changed = []
    for clip in mine, theirs:
        clip = clip.clone()
        change = {name: ("diff", (torch.ones(1152),))}
        assert clip.patcher.add_patches(change) == [name]
        changed.append(clip)
    ((made,), _), ((wanted,), _) = (rows(c, "make it snow", shown) for c in changed)
    alike(made, wanted)
    moved = float((made[0] - plain).norm() / plain.norm())
    assert moved > 0.1, moved
    assert not mine.patcher.link.pictures and not mine.patcher.link.whole


def test_a_lora_of_layers_and_tower_goes_with_the_first_picture(running):
    """The engine says once it is there which of its matrices it takes as they are."""
    import torch
    from comfy.weight_adapter import LoRAAdapter

    mine, theirs, rows = seeing(running)
    shown, prefix, changed = picture(64, 96, 1), "qwen3vl_8b.transformer.", []
    for clip in mine, theirs:
        clip = clip.clone()
        for name, up, down in (
            ("model.layers.0.self_attn.q_proj", 4096, 4096),
            ("visual.merger.linear_fc2", 4096, 4608),
        ):
            seed = torch.Generator().manual_seed(up + down)
            a, b = (torch.randn(n, 4, generator=seed) / 16 for n in (up, down))
            change = LoRAAdapter(set(), (a, b.T, 4.0, None, None, None))
            assert clip.patcher.add_patches({f"{prefix}{name}.weight": change})
        changed.append(clip)
    ((plain, *_),), _ = rows(theirs, "make it snow", shown)
    ((made,), _), ((wanted,), _) = (rows(c, "make it snow", shown) for c in changed)
    alike(made, wanted)
    assert float((made[0] - plain).norm() / plain.norm()) > 0.1
    link, weights = changed[0].patcher.link, changed[0].patcher.weight_set()
    assert not link.whole and weights.changes("visual.") and len(weights.replaced) == 1
    assert link.steadily(lambda: link.set_name(weights))


def test_a_picture_that_the_engine_refuses_stays_comfyuis(running):
    mine, theirs, rows = seeing(running)
    shown, link = picture(64, 96, 1), mine.patcher.link
    wanted = rows(theirs, "make it snow", shown)[0][0]
    with mock.patch.dict(os.environ, REFERENCE_REFUSES="pictures"):
        with mock.patch("logging.warning") as warned:
            alike(rows(mine, "make it snow", shown)[0][0], wanted)
    (((said_,), _),) = warned.call_args_list
    assert "the pictures of Qwen3-VL 8B itself" in said_ and "sees nothing" in said_
    assert link.running and not link.whole and not link.pictures
    # What it could not for a moment it does the next time.
    link.release()
    alike(rows(mine, "make it snow", shown)[0][0], wanted)
    assert len(link.pictures) == 1


def test_what_is_stopped_or_let_go_leaves_nothing_behind(running):
    import comfy.model_management as management
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import torch

    mine = opened(running)
    lora = comfy.utils.load_torch_file(
        str(running.base / "models/loras/qwen-plain.safetensors")
    )
    states = torch.randn(1, 11, 4096, generator=torch.Generator().manual_seed(1))
    noise = torch.randn(1, 64, 12, 16, generator=torch.Generator().manual_seed(2))

    @torch.no_grad()
    def sample(strength):
        model, _ = comfy.sd.load_lora_for_models(mine, None, lora, strength, 0)
        guider = comfy.samplers.CFGGuider(model)
        guider.set_conds([[states, {}]], [[states, {}]])
        guider.set_cfg(1.0)
        sampler, levels = comfy.samplers.ksampler("euler"), torch.tensor([1.0, 0.0])
        guider.sample(noise, torch.zeros_like(noise), sampler, levels, seed=1)

    for strength in (0.1, 0.2, 0.3, 0.4):
        sample(strength)
    link = mine.link
    assert link.held.keys() == link.sets.keys() and len(link.sets) == 2
    asked, ask_engine = [], link.engine.ask

    def stopped(message, *tensors, **hears):
        """The engine has done it as the user's stop comes."""
        ask_engine(message, *tensors)
        asked.append(message)
        if message["do"] == stopped.at:
            raise management.InterruptProcessingException

    for stopped.at in ("weights", "hold"):
        link.engine.ask = stopped
        try:
            sample(0.5)
            raise AssertionError("it was not stopped")
        except management.InterruptProcessingException:
            link.engine.ask = ask_engine
        given = [m for m in asked if m["do"] == stopped.at][-1]
        name = given["set" if stopped.at == "weights" else "name"]
        assert asked[-1] == {"do": "drop", "name": name}
        assert name not in link.sets and not any(name in h for h in link.held.values())
    sample(0.5)
    assert link.running and not link.whole
    mine.detach()


def test_the_words_on_a_file_that_splash_does_not_take(running):
    import torch
    from safetensors.torch import save_file

    opened(running)
    words = plugin("words")
    with tempfile.TemporaryDirectory() as folder:
        name = f"{folder}/qwen_image_2.1_turbo_fp8_e5m2.safetensors"
        save_file({"a.weight": torch.zeros(2, 2, dtype=torch.float8_e5m2)}, name)
        assert words.of_file(name) == (
            "this file's weights are fp8 of the kind e5m2. Take the int8 one: "
            "qwen_image_2.1_turbo_int8_convrot.safetensors"
        )
        name = f"{folder}/qwen_image_2.1_turbo_fp8_scaled.safetensors"
        save_file({"a.weight": torch.zeros(2, 2, dtype=torch.float8_e4m3fn)}, name)
        assert words.of_file(name) is None
    for name in ("qwen", "qwen-int8"):
        file = running.base / f"models/diffusion_models/{name}.safetensors"
        assert words.of_file(str(file)) is None


# By GGUF's number of a type, where the 16-bit numbers of a block lie, and a checksum of what
# llama.cpp's package gguf 0.19.0 makes of 8 blocks of random bytes.
GGUF_TYPES = {
    2: ([0], 0x9ED61705),
    3: ([0, 2], 0xA04AC4E9),
    6: ([0], 0xF078AE9B),
    7: ([0, 2], 0x183EDA0A),
    8: ([0], 0x70490653),
    10: ([80, 82], 0xDF80DBF1),
    11: ([108], 0xA78F1BDA),
    12: ([0, 2], 0x1EDCB299),
    13: ([0, 2], 0x5EB77E3),
    14: ([208], 0xD048335C),
}


def test_the_numbers_and_names_of_a_gguf(running):
    import tiny
    import torch

    opened(running)
    gguf = plugin("gguf")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder, "small.gguf")
        for kind, (halves, wanted) in GGUF_TYPES.items():
            values, size, _ = gguf._FORMATS[kind]
            data = bytearray(random.Random(kind).randbytes(8 * size))
            for at in (
                block * size + half + 1 for block in range(8) for half in halves
            ):
                data[at] = data[at] & 0x83 | 0x18  # neither large nor infinite
            tiny.write_gguf(file, {"a": (kind, (8, values), bytes(data))}, "z")
            weight = gguf.read(file)["a"]
            assert gguf.is_packed(weight) and weight.shape == (8, values)
            made = weight.to(torch.float32).dequantize() + 0.0
            assert zlib.crc32(made.numpy().tobytes()) == wanted, kind

        def names(architecture, *stored, **about):
            ones = torch.ones(2, 32).numpy().tobytes()
            tensors = {name: (0, (2, 32), ones) for name in stored}
            tiny.write_gguf(file, tensors, architecture, **about)
            return list(gguf.read(file))

        def refused(says, *given, **about):
            try:
                names(*given, **about) if given else gguf.read(file)
            except gguf.Unreadable as error:
                assert says in str(error), error
            else:
                raise AssertionError(f"a file was taken: {says}")

        assert names("z", "model.diffusion_model.a.weight", "vae.b") == ["a.weight"]
        refused("vision tower", "qwen3vl", "token_embd.weight")
        refused("one of 2 parts", "z", "a", **{"split.count": 2})
        names("z", "a", "b")
        whole = file.read_bytes()
        for length in (*range(4, len(whole) - 1, 7), len(whole) - 1):
            file.write_bytes(whole[:length])
            refused("Download", *())
        assert names("qwen3", "token_embd.weight", "blk.3.attn_output.weight") == [
            "model.embed_tokens.weight",
            "model.layers.3.self_attn.o_proj.weight",
        ]


def test_a_model_is_saved_without_a_word_of_who_computes(running):
    """ComfyUI loads one of integers for that, and the next run has the engine again."""
    import comfy.model_management as management
    import comfy.sd

    opened(running)
    words = plugin("words")
    told = []
    with (
        mock.patch.object(words, "show", lambda node, text: told.append(text)),
        mock.patch.object(words, "toast", lambda node, text: told.append(text)),
    ):
        for kind in ("int8", "fp8", "nvfp4"):
            mine = opened(running, f"qwen-{kind}")
            comfy.sd.save_checkpoint(str(running.base / "saved.safetensors"), mine)
            assert mine.link.whole and not told, told
            management.load_models_gpu([mine])
            assert not mine.link.whole and not told, told
            management.unload_all_models()


def test_a_gguf_with_a_lora_keeps_its_size_where_comfyui_computes(running):
    import comfy.lora
    import comfy.model_management as management
    import comfy.ops
    import comfy.sd
    import comfy.utils
    import torch

    opened(running)
    model, link, gguf = map(plugin, ("model", "link", "gguf"))
    models = running.base / "models"
    mine = model.open_model(str(models / "diffusion_models/qwen-gguf.gguf"))
    for name in ("plain", "lokr"):
        lora = comfy.utils.load_torch_file(
            str(models / f"loras/qwen-{name}.safetensors")
        )
        mine, _ = comfy.sd.load_lora_for_models(mine, None, lora, 0.7, 0)
    module = mine.model
    before = management.module_size(module)

    def packed():
        return sum(gguf.is_packed(weight) for weight in module.parameters())

    # What each layer is to compute with: its patches, each of them once.
    patched = {}
    for key, patches in mine.patches.items():
        weight = comfy.utils.get_attr(module, key)
        numbers = weight.dequantize() if gguf.is_packed(weight) else weight.detach()
        numbers = numbers.to(torch.float32, copy=True)
        patched[key] = comfy.lora.calculate_weight(patches, numbers, key)

    def right():
        for key, wanted in patched.items():
            layer = comfy.utils.get_attr(module, key.removesuffix(".weight"))
            kind, device = torch.float32, wanted.device
            made, _ = comfy.ops.cast_bias_weight(layer, dtype=kind, device=device)
            assert (made - wanted).norm() < 0.01 * wanted.norm(), key

    count = packed()
    assert count
    management.load_models_gpu([mine])
    mine.let_comfyui(link.NeedsComfyUI("a test wants it"))
    late = [layer for layer in module.modules() if getattr(layer, "weight_function", 0)]
    assert len(late) == 4 and packed() == count, len(late)
    right()
    # Short of memory, ComfyUI lets a part go and takes it in again.
    for part in (0.4, 0.8):
        assert mine.partially_unload(mine.offload_device, part * before)
        right()
        management.load_models_gpu([mine])
        assert mine.link.whole
        right()
    size = management.module_size(module)
    assert size == before and mine.loaded_size() == size, (
        before,
        size,
        mine.loaded_size(),
    )
    mine.unpatch_model()
    assert not any(layer.weight_function for layer in late)
    # Where the weights themselves are wanted they are numbers, with their patches.
    management.unload_all_models()
    management.load_models_gpu([mine], force_patch_weights=True)
    assert packed() == count - 4
    management.unload_all_models()
    assert packed() == count


def test_what_a_gguf_does_not_open_as_is_said_and_what_comfyui_cannot_compute(running):
    import comfy.utils
    import tiny

    opened(running)
    names = "model", "link", "gguf", "text", "words"
    model, link, gguf, text, words = map(plugin, names)
    told = []

    def fails(work, says):
        try:
            work()
        except (gguf.Unreadable, RuntimeError) as error:
            assert says in str(error) and told.pop() == str(error), error
        else:
            raise AssertionError(f"nothing was wrong: {says}")

    file = running.base / "small.gguf"
    kinds = {"T5": "enc.blk.0.attn_q.weight", "qwen2vl": "blk.0.attn_q.weight"}
    path = str(running.base / "models/diffusion_models/qwen-gguf.gguf")
    with mock.patch.object(words, "toast", lambda node, why: told.append(why)):
        for architecture, name in kinds.items():
            tiny.write_gguf(file, {name: (0, (2, 32), bytes(256))}, architecture)
            clip = functools.partial(text.open_clip, str(file), None, [])
            fails(clip, "holds no text encoder")
        mine = model.open_model(path)
        values, size, _ = gguf._FORMATS[8]
        engines = {8: (values, size, gguf._not_here)}  # as of an IQ type
        with mock.patch.dict(gguf._FORMATS, engines):
            needs = link.NeedsComfyUI("a test wants it")
            fails(lambda: mine.let_comfyui(needs), "a test wants it. ComfyUI cannot")
            lokr = str(running.base / "models/loras/qwen-lokr.safetensors")
            lokr = comfy.utils.load_torch_file(lokr)
            other, _ = comfy.sd.load_lora_for_models(mine, None, lokr, 0.7, 0)

            def changed():
                try:
                    other.weight_set()
                except link.NeedsComfyUI as needs:
                    other.let_comfyui(needs)

            fails(changed, "otherwise than a LoRA does. Without that node")


def test_fp8_with_the_names_of_torchao_opens_as_comfy_orgs(running):
    import comfy.quant_ops
    import torch

    opened(running)
    folder = running.base / "models/diffusion_models"
    theirs = {}
    for name, tensor in load_file(folder / "qwen-fp8.safetensors").items():
        if name.endswith(".comfy_quant"):
            continue
        if tensor.dtype == torch.float8_e4m3fn:
            name = name.replace(".weight", "._weight_qdata")
        theirs[name.replace(".weight_scale", "._weight_scale")] = tensor
    file = str(running.base / "torchao.safetensors")
    save_file(theirs, file)
    mine, same = plugin("model").open_model(file), opened(running, "qwen-fp8")
    assert type(mine) is type(same) is plugin("patcher").SplashPatcher
    weights = dict(same.model.named_parameters())
    for name, weight in mine.model.named_parameters():
        one, other = weight.detach(), weights.pop(name).detach()
        assert type(one) is type(other), name
        if isinstance(one, comfy.quant_ops.QuantizedTensor):
            one, other = one.dequantize(), other.dequantize()
        assert one.equal(other), name
    assert not weights


def test_splash_is_behind_the_loader_of_the_pack_for_gguf(running):
    import folder_paths
    import nodes

    opened(running)
    stock = plugin("stock")
    words = plugin("words")
    folder = str(running.base / "models/diffusion_models")
    folder_paths.folder_names_and_paths["unet_gguf"] = [folder], {".gguf"}
    given, told = [], []

    class Theirs:
        FUNCTION = "load_unet"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"unet_name": (["qwen-gguf.gguf"],)}}

        def load_unet(self, unet_name):
            given.append(unet_name)
            return ("theirs",)

    with (
        mock.patch.dict(nodes.NODE_CLASS_MAPPINGS, UnetLoaderGGUF=Theirs),
        mock.patch.object(words, "show", lambda node, text: told.append(text)),
    ):
        for _ in range(2):  # at each prompt
            assert stock.replace_gguf_loaders("prompt") == "prompt"
        loader = nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]
        assert issubclass(loader, Theirs) and loader.__mro__[1] is Theirs

        def load():
            (made,) = loader().load(splash_node="0", unet_name="qwen-gguf.gguf")
            return type(made)

        assert load() is plugin("patcher").SplashPatcher and not given and not told
        with mock.patch.dict(plugin("families").FAMILIES, clear=True):
            assert load() is str and given == ["qwen-gguf.gguf"]
        assert told == ["ComfyUI computes this: Splash does not know it"]


def test_the_pack_loads_text_encoders_that_splash_does_not_have(running):
    """With a line under the node, and a notice only of what its user can do about a file."""
    import folder_paths
    import nodes
    import tiny

    opened(running)
    stock = plugin("stock")
    words = plugin("words")
    folder = running.base / "clips"
    folder.mkdir()
    for name, architecture in (("t5", "t5encoder"), ("vl", "qwen3vl")):
        tensors = {"token_embd.weight": (0, (2, 32), bytes(256))}
        tiny.write_gguf(folder / f"{name}.gguf", tensors, architecture)
    folder_paths.folder_names_and_paths["clip_gguf"] = [str(folder)], {".gguf"}

    class Theirs:
        FUNCTION = "load_clip"

        @classmethod
        def INPUT_TYPES(cls):
            files, kinds = ["t5.gguf", "vl.gguf"], ["wan", "qwen_image"]
            return {"required": {"clip_name": (files,), "type": (kinds,)}}

        def load_clip(self, clip_name, type):
            return (clip_name,)

    under, noticed = [], []
    with (
        mock.patch.dict(nodes.NODE_CLASS_MAPPINGS, CLIPLoaderGGUF=Theirs),
        mock.patch.object(words, "show", lambda node, text: under.append(text)),
        mock.patch.object(words, "toast", lambda node, text: noticed.append(text)),
    ):
        stock.replace_gguf_loaders("prompt")
        loader = nodes.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"]()
        for name, says in (("t5.gguf", "text encoder"), ("vl.gguf", "vision tower")):
            made = loader.load(splash_node="0", clip_name=name, type="wan")
            assert made == (name,) and says in under.pop() and not under
        (only,) = noticed
        assert "vision tower" in only


class Later:
    """As a model of a later ComfyUI's may be, whose forward takes more."""

    dim, clip_text_pooled_proj, masked_pad_multiple = 3840, None, None

    def __init__(self, layer="a layer"):
        self.ref_latent_proj = layer  # of Ideogram 4.6 alone

    def _forward(self, x, timesteps, context, scale=1.0, more=None, **kwargs):
        pass


def test_ideogram_of_another_version_is_called_what_it_is(running):
    opened(running)
    ideogram = plugin("families").FAMILIES["ideogram4"]
    ours, older = Later(), Later(layer=None)
    assert ideogram.title(ours) == "Ideogram 4.6"
    assert ideogram.only_comfyui(ours, {}) is None
    assert ideogram.title(older) == "Ideogram 4.0"
    assert ideogram.only_comfyui(older, {}) == "Splash has Ideogram 4.6 alone"


# What ComfyUI's models read in `transformer_options`, and the plugin knows of: what a node sets
# there goes to the engine, or has ComfyUI compute it. The last two are about its own speed.
OPTIONS = {
    "patches",
    "patches_replace",
    "seamless_tiling",
    "rope_options",
    "sample_sigmas",
    "minimax_h3_sigma_shift_video",
    "minimax_h3_sigma_shift_audio",
    "qwen_image21_cache",
    "cond_or_uncond",
}


def test_what_a_later_comfyui_adds_is_not_passed_over(running):
    import torch

    opened(running)
    model = Later()
    for family in plugin("families").FAMILIES.values():

        def why(family=family, **given):
            return family.only_comfyui(model, family.call(model, "xtc", given))

        assert why() is why(scale=1.0, more=[], unread=1) is None
        for given in ({"scale": 2.0}, {"more": torch.zeros(1)}):
            (name,) = given
            assert why(**given) == f"the workflow gives the model `{name}`", family.name
    # Nodes reach the models by these too, which no signature names.
    options, patches = set(), set()
    for name in ("qwen_image21", "lumina", "ideogram4", "minimax"):
        source = Path(running.folder, f"comfy/ldm/{name}/model.py").read_text()
        options |= {*re.findall(r'transformer_options\.get\("(\w+)"', source)}
        patches |= {*re.findall(r'patches(?:", {}\))?(?:\.get\(|\[)"(\w+)"', source)}
        patches |= {*re.findall(r'"(\w+)" in patches\b', source)}
    assert "seamless_tiling" in options and "double_block" in patches
    assert not options - OPTIONS, "ComfyUI's models read options that are new"
    new = patches - {*plugin("between").BETWEEN, "attn1_patch", "dit"}
    assert not new, f"ComfyUI's models have new places for patches: {new}"


def test_a_program_that_is_no_engine_of_splashs_holds_nobody_up(running):
    opened(running)
    engine = plugin("engine")
    with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ):
        program = Path(folder, "splash")
        os.environ["SPLASH_ENGINE"] = str(program)

        def refusal(says, look=lambda: None):
            """Why it is not taken, and none of it is left."""
            program.write_text(f"#!/bin/sh\necho $$ > {folder}/id\n{says}\nexec cat\n")
            program.chmod(0o755)
            try:
                engine.start(look)
            except (engine.NoEngine, KeyboardInterrupt) as error:
                gone(int(Path(folder, "id").read_text()))
                return error
            raise AssertionError("it was taken")

        for says in ("echo hello", "echo 3", """echo '{"event": "progress"}'"""):
            assert "does not know the command `steps`" in str(refusal(says)), says
        # One that says nothing is waited for until the user stops the workflow.
        looks = mock.Mock(side_effect=[None, None, KeyboardInterrupt])
        assert isinstance(refusal("", looks), KeyboardInterrupt)


def test_the_loader_of_another_pack_keeps_its_options(running):
    import folder_paths
    import nodes
    from comfy.model_patcher import ModelPatcher

    opened(running)
    stock = plugin("stock")
    words = plugin("words")
    folder = str(running.base / "models/diffusion_models")
    folder_paths.add_model_folder_path("diffusion_models", folder)
    given, told = [], []

    class Swapping(nodes.UNETLoader):
        FUNCTION = "swap"

        @classmethod
        def INPUT_TYPES(cls):
            taken = super().INPUT_TYPES()
            return taken | {"optional": {"block_swap": ("INT", {"default": 0})}}

        def swap(self, block_swap=0, **inputs):
            given.append(block_swap)
            return self.load_unet(**inputs)

    class Other:
        """Not built on ComfyUI's."""

    file = {"unet_name": "qwen.safetensors", "weight_dtype": "default"}
    mapping = {"UNETLoader": Swapping, "VAELoader": Other}
    with (
        mock.patch.dict(nodes.NODE_CLASS_MAPPINGS, mapping),
        mock.patch.object(words, "show", lambda node, text: told.append(text)),
        mock.patch.object(words, "notice", lambda *of: told.append(of[1:])),
    ):
        stock.replace_loaders()
        assert nodes.NODE_CLASS_MAPPINGS["VAELoader"] is Other
        loader = nodes.NODE_CLASS_MAPPINGS["UNETLoader"]
        assert "block_swap" in loader.INPUT_TYPES()["optional"]

        def load(**more):
            (made,) = getattr(loader(), loader.FUNCTION)(**file, **more)
            return type(made)

        ours, theirs = plugin("patcher").SplashPatcher, ModelPatcher
        # As it is by itself Splash takes it; with an option, or where a node of a pack
        # calls it, the pack's own code has it.
        assert load(splash_node="0", block_swap=0) is ours and not told
        assert load(splash_node="0", block_swap=3) is theirs
        why = "block_swap is 3. Set it to 0, and Splash computes it"
        assert told == [
            ("Qwen-Image-2.1", why),
            "ComfyUI computes this: block_swap is 3",
        ]
        assert load() is theirs and given == [0, 3, 0]
        with mock.patch.dict(plugin("families").FAMILIES, clear=True):
            assert load(splash_node="0") is theirs
        assert told[2:] == ["ComfyUI computes this: Splash does not know it"]


def test_a_prompt_is_written_out_by_the_splash_that_computes(running):
    opened(running)
    engine = plugin("engine")
    with tempfile.TemporaryDirectory() as folder:
        old, new = Path(folder, "Old.app"), Path(folder, "new")
        for program, does in (
            (old / engine.RUNTIME / "engine/splash", "exit 2"),
            (new / "bin/splash", f'exec "{HERE}/reference" "$@"'),
        ):
            root = program.parents[1]
            for file in (program, root / "install/launcher.py"):
                file.parent.mkdir(parents=True)
                file.touch()
            program.write_text(f"#!/bin/sh\n{does}\n")
            program.chmod(0o755)
            (root / "python/bin").mkdir(parents=True)
            (root / "python/bin/python3").symlink_to(sys.executable)
        path = {"PATH": f"{new}/bin:{os.environ['PATH']}"}
        with (
            mock.patch.dict(os.environ, path),
            mock.patch.multiple(engine, APPS=(str(old),), chosen=(None, None)),
        ):
            del os.environ["SPLASH_ENGINE"]
            python, *_, script = engine.script("launcher.py")
        new = new.resolve()
        assert (python, script) == (
            f"{new}/python/bin/python3",
            f"{new}/install/launcher.py",
        )


def opened(running, name="qwen"):
    """A model of a running ComfyUI's folder, opened by the plugin in this process."""
    os.environ |= {
        "SPLASH_ENGINE": str(HERE / "reference"),
        "REFERENCE_PYTHON": sys.executable,
        "REFERENCE_COMFYUI": running.folder,
    }
    path = str(running.base / f"models/diffusion_models/{name}.safetensors")
    return plugin("model").open_model(path)


def plugin(name):
    """One of the plugin's files in this process, without the nodes that its __init__ gives ComfyUI."""
    if "splash_plugin" not in sys.modules:
        package = sys.modules["splash_plugin"] = types.ModuleType("splash_plugin")
        package.__path__ = [str(PLUGIN)]
    return importlib.import_module(f"splash_plugin.{name}")


def gone(process):
    for _ in range(100):
        try:
            os.kill(process, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError(f"engine {process} still runs")


def test_comfyuis_own_loaders_use_splash_where_it_opened_comfyui(comfy):
    def own(noise=7, **options):
        """The workflow as it is with ComfyUI's loader, and an option set in that."""

        def change(g):
            g.nodes["0"]["inputs"].update(options)

        return graph(change, splash=False, noise=noise)

    made = comfy.latents(own())
    lines = comfy.new_lines()
    assert said(lines) == ["load", "weights", "hold"] + 3 * ["step"]
    assert lines[0]["attention_activations"] is None and lines[0]["ane"] is True
    by_splashs = comfy.latents(graph())
    assert all(by_splashs[name].equal(made[name]) for name in made)
    comfy.new_lines()

    def packs(g):
        g.nodes["0"] = node("UnetLoaderGGUF", unet_name="qwen-gguf.gguf")

    comfy.latents(graph(packs, splash=False))
    assert comfy.new_lines()[0]["model"].endswith("/qwen-gguf.gguf")
    # What a user sets in the loader is ComfyUI's to do, and it says so in place of what the
    # run before said, and what to do about it; and what Splash does not know.
    assert texts_of(own(noise=8))[-1].startswith("Splash computed 3 steps")
    comfy.new_lines(), comfy.new_log()
    notices = []
    (said_now,) = texts_of(own(weight_dtype="fp8_e4m3fn"), notices)
    assert said_now == "ComfyUI computes this: weight_dtype is fp8_e4m3fn"
    assert notices == [
        "ComfyUI computes Qwen-Image-2.1 itself, more slowly: weight_dtype is fp8_e4m3fn. "
        "Set it to default, and Splash computes it"
    ]
    assert "ComfyUI computes Qwen-Image-2.1" in comfy.new_log()
    pixels = node("VAELoader", vae_name="pixel_space")
    done = comfy.run({"0": pixels, "1": node("PreviewAny", source=["0", 0])})
    assert done["status"]["status_str"] == "success", done["status"]
    assert not comfy.new_lines()
    assert "ComfyUI computes" not in comfy.new_log()


def test_comfyuis_own_loader_of_a_prompts_encoder_uses_splash_too(comfy):
    def states(device):
        workflow = survey.Prompt("qwen3-4b", splash=False)
        workflow.nodes["0"]["inputs"]["device"] = device
        return comfy.latents(workflow.finish())

    made = states("default")
    assert said(comfy.new_lines()) == ["load", "weights", "encode"]
    comfy.new_log()
    by_comfyui = states("cpu")
    assert not comfy.new_lines()
    assert "Qwen3 4B itself, more slowly: device is cpu. Set it to" in comfy.new_log()
    assert all(by_comfyui[name].allclose(made[name], atol=1e-2) for name in made)


def test_splash_options_change_how_a_model_is_computed_without_opening_it_again(comfy):
    seeds = iter(range(100, 200))

    def loads(model="qwen", splash=True, **options):
        """The load messages of a run with these options, and none if there is no such node."""
        chosen = {
            "attention_activations": "Default",
            "neural_engine": True,
            "sparse_attention": False,
        }

        def change(g):
            if options:
                g.patch("SplashOptions", **chosen | options)

        comfy.latents(graph(change, splash, model, noise=next(seeds)))
        return [line for line in comfy.new_lines() if line.get("do") == "load"]

    loads()
    comfy.new_log()
    assert not loads(neural_engine=True)  # as it is without the node
    (alone,) = loads(neural_engine=False, attention_activations="16-bit")
    assert (alone["ane"], alone["attention_activations"]) == (False, "bf16")
    assert not loads(neural_engine=False, attention_activations="16-bit")
    # To a model of pictures it is all one whether videos attend sparsely.
    (again,) = loads(sparse_attention=True)
    assert again["ane"] is True and again["sparse_attention"] is False
    assert again["engine"] == alone["engine"]
    assert "model_type" not in comfy.new_log()  # ComfyUI has not opened the file again
    assert loads("h3", sparse_attention=True)[0]["sparse_attention"] is True
    # A model of ComfyUI's own goes on as it was.
    assert not loads(splash=False, neural_engine=False)


def test_what_is_translated_is_there(comfy):
    for file in server.PLUGIN.glob("locales/*/nodeDefs.json"):
        for name, texts in json.loads(file.read_text()).items():
            about = ask(f"/object_info/{name}")[name]
            inputs = about["input"]["required"] | about["input"].get("optional", {})
            assert texts["inputs"].keys() == inputs.keys(), (file.parent.name, name)
            assert len(texts.get("outputs", {})) <= len(about["output"]), name


# A Splash whose command says what it was asked, and refuses a prompt that says so.
COMMAND = """
import json, os, sys
asked = sys.argv[1:]
files = [a for a in asked if a.endswith(".png")]
told = {"event": "rewritten", "prompt": json.dumps([asked, list(map(os.path.getsize, files))]), "ratio": "3:2"}
if asked[-1] == "refuse":
    told = {"event": "error", "message": "no Splash server answers on port 8000"}
if asked[-1] == "wrong":
    sys.exit("usage: splash generate\\nsplash generate: error: --size must be WxH")
print(json.dumps(told if os.environ["HF_HUB_OFFLINE"] == "1" else {}))
"""


def test_a_prompt_is_written_out_by_splashs_own_command(comfy):
    splash = comfy.base / "splash"
    for folder in ("engine", "install", "python/bin"):
        (splash / folder).mkdir(parents=True, exist_ok=True)
    (splash / "install/launcher.py").write_text(COMMAND)
    (splash / "engine/splash").write_text(f'#!/bin/sh\nexec "{HERE}/reference" "$@"\n')
    (splash / "engine/splash").chmod(0o755)
    if not (splash / "python/bin/python3").exists():
        (splash / "python/bin/python3").symlink_to(sys.executable)

    def written(prompt, model="MiniMax-H3 video", **more):
        picture = {"class_type": "SplashTestImage"}
        picture["inputs"] = dict(width=64, height=32, frames=1, seed=1)
        given = dict(prompt=prompt, model=model, width=832, height=480, seconds=5.0)
        asked = node("SplashFullerPrompt", port=8000, **given | more)
        shown = node("PreviewAny", source=["1", 0])
        return {"0": picture, "1": asked, "2": shown}

    def asked(prompt, *given, **more):
        done = comfy.run(written(prompt, *given, **more))
        assert done["status"]["status_str"] == "success", done["status"]
        return json.loads(done["outputs"]["2"]["text"][0])

    head = ["generate", "--json", "--rewrite", "--model"]
    words, files = asked("-a fox", first_frame=["0", 0])
    assert words[:9] == [
        *head,
        "Comfy-Org/MiniMax-H3",
        "--port",
        "8000",
        "--size",
        "832x480",
    ]
    assert words[9:12] == ["--seconds", "5", "--first-frame"]
    assert words[13:] == ["--", "-a fox"] and len(files) == 1 and files[0] > 64
    more = {
        "width": 0,
        "height": 0,
        "images.image_0": ["0", 0],
        "images.image_1": ["0", 0],
    }
    words, files = asked("snow", "Ideogram 4.6", **more)
    assert words[3:7] == [
        "--model",
        "ideogram-ai/Ideogram-4.6-dev-Comfy",
        "--port",
        "8000",
    ]
    assert [words[7], words[9]] == ["--reference", "--reference"] and len(files) == 2
    assert "no Splash server answers on port 8000" in comfy.error(written("refuse"))
    assert "--size must be WxH" in comfy.error(written("wrong"))


ON_THE_GPU = {
    "gpu": True,
    "flags": ["--use-pytorch-cross-attention"],
    "REFERENCE_DEVICE": "gpu",
}
# The settings of the ComfyUI that a test runs in; the others share one.
OWN = {
    test_a_step_is_stopped_and_tells_how_far_it_is: {"REFERENCE_SECONDS": "3"},
    test_a_stop_holds_though_the_engine_ends_of_it: {
        "REFERENCE_SECONDS": "3",
        "REFERENCE_CRASH": "cancel",
    },
    test_an_engine_that_ends_is_started_again: {"REFERENCE_CRASH": "3"},
    test_an_engine_that_ends_with_a_controlnet_is_started_again: {
        "REFERENCE_CRASH": "2"
    },
    test_an_engine_that_ends_twice_with_a_controlnet_leaves_it_to_comfyui: ON_THE_GPU
    | {"REFERENCE_CRASH": "2,3"},
    test_an_engine_that_ends_between_patches_is_started_again: {"REFERENCE_CRASH": "5"},
    test_a_controlnet_that_the_engine_refuses_goes_by_hand_over: {
        "REFERENCE_REFUSES": "qwen"
    },
    test_a_size_that_the_engine_refuses_leaves_its_controlnet_as_it_is: {
        "REFERENCE_REFUSES": "large"
    },
    test_a_refused_controlnet_costs_nothing_outside_its_steps: {
        "REFERENCE_REFUSES": "z-image"
    },
    test_of_two_controlnets_the_refused_one_alone_stays_with_comfyui: {
        "REFERENCE_REFUSES": "refused"
    },
    test_a_bypass_lora_goes_once_whatever_its_strength: ON_THE_GPU,
    test_a_controlnet_is_loaded_once_comfyui_computes_the_model: ON_THE_GPU,
    test_a_controlnet_is_loaded_where_a_patch_comes_with_the_call: ON_THE_GPU,
    test_an_engine_of_another_version_leaves_it_to_comfyui: {"REFERENCE_PROTOCOL": "2"},
    test_an_engine_that_cannot_leaves_it_to_comfyui: {"REFERENCE_REFUSES": "all"},
    test_without_splash_comfyui_does_it: {"SPLASH_ENGINE": "/nowhere"},
    test_of_two_copies_the_chosen_one_gives_the_nodes: {"SPLASH_PLUGIN": "/nowhere"},
    test_the_engine_ends_with_what_needs_it: {},
    test_a_prompt_is_written_out_by_splashs_own_command: {
        "SPLASH_ENGINE": "splash/engine/splash"
    },
    test_comfyuis_own_loaders_use_splash_where_it_opened_comfyui: {
        "SPLASH_STOCK_LOADERS": "1"
    },
    test_comfyuis_own_loader_of_a_prompts_encoder_uses_splash_too: {
        "SPLASH_STOCK_LOADERS": "1"
    },
}


def main(folder, *names):
    server.use(folder)
    import tiny

    tests = [
        t
        for name, t in globals().items()
        if name.startswith("test_") and (not names or name in names)
    ]
    shared, failed = None, 0
    with tempfile.TemporaryDirectory(prefix="splash-models-") as models:
        tiny.make(Path(models), ("z", "h3", "text"))
        survey.loras(Path(models) / "loras")
        for test in tests:
            if test in OWN:
                if shared:
                    shared.end()
                    shared = None
                comfy = ComfyUI(folder, models, **OWN[test])
            else:
                comfy = shared = shared or ComfyUI(folder, models)
            began = time.time()
            try:
                test(comfy)
                print(
                    f"ok      {test.__name__} ({time.time() - began:.1f} s)", flush=True
                )
            except Exception as error:
                failed += 1
                where = traceback.extract_tb(error.__traceback__)[1].line
                print(
                    f"FAILED  {test.__name__}: {type(error).__name__}: {error}, {where}\n{comfy.log()[-2500:]}",
                    flush=True,
                )
            if comfy is not shared:
                comfy.end()
        if shared:
            shared.end()
    sys.exit(bool(failed))


if __name__ == "__main__":
    main(*sys.argv[1:])
