"""The image node and its client against FakeSplashImage, with ComfyUI's
modules stubbed in sys.modules (comfy_stubs)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging

import numpy as np
import pytest
from PIL import Image

import comfy_stubs
from comfyui_splash import convert, launcher, options
from comfyui_splash.splash_client import SplashClient, SplashError, SplashInterrupted
from conftest import free_port, start_fake
from fake_splash import IMAGE_MODEL, FakeSplash, FakeSplashImage, make_png
from test_launcher import argvs, fake_bin  # noqa: F401 (fixture)
from test_nodes import stubbed  # noqa: F401 (fixture)

ADVANCED = ["min_generation_area", "base_url", "api_key", "auto_start", "unload_comfy_models"]


@pytest.fixture
async def image_fake():
    """A running FakeSplashImage on 127.0.0.1; yields (fake, base_url)."""
    state = FakeSplashImage()
    runner, url = await start_fake(state)
    try:
        yield state, url
    finally:
        await runner.cleanup()


def _small_answer(width=8, height=8):
    return {"created": 0, "data": [{"b64_json": base64.b64encode(make_png(width, height)).decode()}]}


async def _run(nodes, url, **kwargs):
    values = {"prompt": "a red bicycle", "size": "1024x1024", "seed": 5, "base_url": url,
              "auto_start": False, **kwargs}
    return await nodes.SplashH3Image.execute(**values)


# ---- schema ----------------------------------------------------------------


def test_image_schema(stubbed):
    nodes, _, _ = stubbed
    schema = nodes.SplashH3Image.define_schema()
    assert (schema.node_id, schema.display_name, schema.category) == (
        "SplashH3Image", "Splash H3 Image", "image/Splash")
    assert [o.io_type for o in schema.outputs] == ["IMAGE"]
    assert [i.id for i in schema.inputs] == ["prompt", "size", "seed", *ADVANCED]
    by_id = {i.id: i for i in schema.inputs}
    assert by_id["size"].options == ["2048x2048", "1024x1024", "4096x4096",
                                     "2304x1728", "1728x2304", "2560x1440", "1440x2560"]
    assert by_id["size"].default == "2048x2048"
    seed, area = by_id["seed"], by_id["min_generation_area"]
    assert (seed.min, seed.max, seed.default, seed.control_after_generate) == (0, 2**32 - 1, 42, True)
    assert (area.min, area.max, area.step, area.default) == (0, 4096 * 4096, 1024, 0)
    assert all(by_id[name].advanced for name in ADVANCED)
    assert {name: by_id[name].default for name in ADVANCED[1:]} == {
        "base_url": "http://127.0.0.1:8001", "api_key": "", "auto_start": True, "unload_comfy_models": True}


async def test_extension_lists_the_image_node(stubbed):
    nodes, _, _ = stubbed
    assert nodes.SplashH3Image in await nodes.SplashExtension().get_node_list()


@pytest.mark.parametrize("size", options.IMAGE_SIZES)
def test_every_offered_size_is_in_the_servers_range(size):
    # The server's rule (server/image_generation.py, output_size): sides 32 to 8192, aspect 1:3 to 3:1.
    width, height = map(int, size.split("x"))
    assert 32 <= width <= 8192 and 32 <= height <= 8192 and 1 / 3 <= width / height <= 3


# ---- requests ----------------------------------------------------------------


async def test_image_execute(stubbed, image_fake):
    nodes, mm, _ = stubbed
    state, url = image_fake
    out = await _run(nodes, url)
    (image,) = out.args
    assert state.posts[0].json == {"prompt": "a red bicycle", "size": "1024x1024", "seed": 5}
    assert state.posts[0].content_type == "application/json"
    assert image.shape == (1, 1024, 1024, 3) and image.dtype == np.float32
    assert np.allclose(image[0, 0, 0], np.array([40, 120, 200]) / 255.0)
    assert mm.unloads == 1 and mm.empties == 1
    assert comfy_stubs.ProgressBar.instances[-1].updates[-1][0] == 100


@pytest.mark.parametrize("size", options.IMAGE_SIZES)
async def test_each_size_is_sent_and_taken(image_fake, size):
    state, url = image_fake
    state.answer = _small_answer()
    png = await SplashClient(url).generate_image(options.image_fields("x", size, 1))
    assert png.startswith(b"\x89PNG") and state.posts[-1].json["size"] == size


async def test_min_generation_area_sent_only_when_set(stubbed, image_fake):
    nodes, _, _ = stubbed
    state, url = image_fake
    state.answer = _small_answer()
    await _run(nodes, url, min_generation_area=1024 * 1024)
    await _run(nodes, url, min_generation_area=0)
    assert state.posts[0].json["min_generation_area"] == 1048576
    assert "min_generation_area" not in state.posts[1].json


async def test_non_english_prompt_reaches_the_server_intact(stubbed, image_fake):
    nodes, _, _ = stubbed
    state, url = image_fake
    state.answer = _small_answer()
    prompt = "一只橘猫坐在窗台上，窗外下着雪。Ünïcödé ✓"
    await _run(nodes, url, prompt=prompt)
    assert state.posts[0].json["prompt"] == prompt
    assert json.loads(state.posts[0].raw.decode("utf-8"))["prompt"] == prompt


async def test_api_key_sent_on_request_and_status(image_fake):
    state, url = image_fake
    state.api_key = "k3y"
    state.hold = asyncio.Event()
    asyncio.get_running_loop().call_later(0.3, state.hold.set)
    seen = []
    await SplashClient(url, "k3y", poll_interval=0.05).generate_image(
        options.image_fields("x", "1024x1024", 1), on_progress=seen.append)
    assert state.posts[0].headers["Authorization"] == "Bearer k3y"
    assert seen and seen[0]["running"] == {"phase": "denoise", "step": 3, "steps": 6}


async def test_progress_text_and_bar(stubbed, image_fake):
    nodes, _, server = stubbed
    state, url = image_fake
    state.answer = _small_answer()
    state.hold = asyncio.Event()
    asyncio.get_running_loop().call_later(0.3, state.hold.set)
    await _run(nodes, url)
    texts = [t for node, t in server.texts if node == "7"]
    assert any(t.startswith("denoise 3/6 · ") for t in texts)
    values = [v for v, _ in comfy_stubs.ProgressBar.instances[-1].updates]
    assert 10 + 80 * 3 // 6 in values and values[-1] == 100


def test_image_progress_mapping(stubbed):
    nodes, _, _ = stubbed
    progress = nodes._image_progress
    assert progress({"queued": 2, "running": None}, 0) == ("queued · 2 waiting", 0)
    assert progress({"queued": 0, "running": None}, 7) == ("waiting for the server", 7)
    assert progress({"running": {"phase": "encode", "step": 1, "steps": 1}}, 0) == ("encode 1/1", 5)
    assert progress({"running": {"phase": "denoise", "step": 6, "steps": 6}}, 10) == ("denoise 6/6", 90)
    assert progress({"running": {"phase": "decode", "step": 0, "steps": 0}}, 90) == ("decode", 90)
    # A bar never goes back, also when the server starts another client's request.
    assert progress({"running": {"phase": "encode", "step": 0, "steps": 1}}, 50) == ("encode 0/1", 50)


# ---- errors ------------------------------------------------------------------


async def test_server_refusal_reaches_the_user(stubbed, image_fake):
    nodes, _, _ = stubbed
    state, url = image_fake
    state.reject = (400, "size 100x400: the aspect must be from 1:3 to 3:1", "invalid_request_error")
    with pytest.raises(RuntimeError) as info:
        await _run(nodes, url)
    assert str(info.value) == "Splash invalid_request_error: size 100x400: the aspect must be from 1:3 to 3:1"


async def test_queue_full_is_raised_not_retried(stubbed, image_fake):
    nodes, _, _ = stubbed
    state, url = image_fake
    state.queue_full = True
    with pytest.raises(RuntimeError, match="Splash image_queue_full: 4 image requests are already queued"):
        await _run(nodes, url)
    assert len(state.posts) == 1


async def test_empty_prompt_refused_by_the_server(stubbed, image_fake):
    nodes, _, _ = stubbed
    state, url = image_fake
    with pytest.raises(RuntimeError, match="Splash invalid_request_error: prompt must be a non-empty string"):
        await _run(nodes, url, prompt="")
    assert len(state.posts) == 1


async def test_no_server_and_auto_start_off(stubbed, closed_port):
    nodes, _, _ = stubbed
    with pytest.raises(RuntimeError) as info:
        await _run(nodes, f"http://127.0.0.1:{closed_port}")
    message = str(info.value)
    assert message.startswith("Splash unreachable: no Splash server at ")
    assert "`splash install MiniMaxAI/MiniMax-H3-Image`" in message


async def test_video_server_at_base_url(stubbed, fake):
    nodes, _, _ = stubbed
    _, url = fake
    port = url.rsplit(":", 1)[1]
    with pytest.raises(RuntimeError) as info:
        await _run(nodes, url)
    message = str(info.value)
    assert message.startswith("Splash not_image_server: the server at ")
    assert "serves MiniMaxAI/MiniMax-H3 (video/audio), not the H3 image model" in message
    assert f"`splash serve --model MiniMaxAI/MiniMax-H3-Image --port {port}`" in message


async def test_foreign_server_at_base_url(stubbed, foreign):
    nodes, _, _ = stubbed
    state, url = await foreign(ready_ok=True)
    with pytest.raises(RuntimeError, match="Splash not_image_server: .* serves no model it lists"):
        await _run(nodes, url)
    assert ("POST", "/v1/images/generations") in state.paths


@pytest.mark.parametrize("answer, raw, expected", [
    ({"created": 0, "data": [{"b64_json": base64.b64encode(b"GIF89a not a png").decode()}]}, None,
     "is not a PNG: 16 bytes without the PNG signature"),
    ({"created": 0, "data": [{"b64_json": "%%% not base64"}]}, None, "is not a PNG: 0 bytes"),
    ({"created": 0, "data": []}, None, "holds no data[0].b64_json"),
    (None, b"<html>ok</html>", "holds no data[0].b64_json"),
])
async def test_answer_that_is_not_an_image(stubbed, image_fake, answer, raw, expected):
    nodes, _, _ = stubbed
    state, url = image_fake
    state.answer, state.raw_answer = answer, raw
    with pytest.raises(RuntimeError) as info:
        await _run(nodes, url)
    assert str(info.value).startswith("Splash bad_response: ") and expected in str(info.value)


async def test_interrupt_closes_the_request(stubbed, image_fake):
    nodes, mm, _ = stubbed
    state, url = image_fake
    state.hold = asyncio.Event()
    asyncio.get_running_loop().call_later(0.2, setattr, mm, "interrupt_processing", True)
    with pytest.raises(comfy_stubs.InterruptProcessingException):
        await _run(nodes, url)
    for _ in range(100):
        if state.cancelled:
            break
        await asyncio.sleep(0.01)
    assert state.cancelled == 1


async def test_client_interrupt_raises(image_fake):
    state, url = image_fake
    state.hold = asyncio.Event()
    flag = {"stop": False}
    asyncio.get_running_loop().call_later(0.2, flag.update, {"stop": True})
    with pytest.raises(SplashInterrupted):
        await SplashClient(url).generate_image(
            options.image_fields("x", "1024x1024", 1), is_interrupted=lambda: flag["stop"])


# ---- log line ----------------------------------------------------------------


async def test_request_log_line(stubbed, image_fake, caplog):
    caplog.set_level(logging.INFO, logger="comfyui_splash")
    nodes, _, _ = stubbed
    state, url = image_fake
    state.answer = _small_answer()
    state.api_key = "s3cret"
    prompt = "一只猫 secret words"
    await _run(nodes, url, prompt=prompt, api_key="s3cret", min_generation_area=2048)
    lines = [r.getMessage() for r in caplog.records if r.name == "comfyui_splash"]
    assert len(lines) == 1 and all(r.levelno == logging.INFO for r in caplog.records if r.name == "comfyui_splash")
    [line] = lines
    assert line == (
        f"splash request node=SplashH3Image format=json prompt_chars={len(prompt)} prompt_sha256="
        f"{__import__('hashlib').sha256(prompt.encode()).hexdigest()[:8]} size=1024x1024 seed=5 "
        f"min_generation_area=2048 files=0 base_url={url} job=-")
    assert "secret" not in line and "s3cret" not in line and "猫" not in line


async def test_request_log_line_on_error(stubbed, image_fake, caplog):
    caplog.set_level(logging.INFO, logger="comfyui_splash")
    nodes, _, _ = stubbed
    state, url = image_fake
    state.queue_full = True
    with pytest.raises(RuntimeError):
        await _run(nodes, url)
    [line] = [r.getMessage() for r in caplog.records if r.name == "comfyui_splash"]
    assert line.endswith(f"base_url={url} error=image_queue_full status=503")


# ---- server start ------------------------------------------------------------


async def test_default_base_url_is_the_image_port(stubbed, monkeypatch):
    nodes, _, _ = stubbed
    calls = []

    async def ensure_server(base_url, variant, **kwargs):
        calls.append((base_url, kwargs.get("model")))
        raise SplashError("unreachable", "stop here")

    monkeypatch.setattr(nodes.launcher, "ensure_server", ensure_server)
    for base_url in ("", "  "):
        with pytest.raises(RuntimeError, match="stop here"):
            await nodes.SplashH3Image.execute(prompt="x", size="1024x1024", seed=1, base_url=base_url)
    with pytest.raises(RuntimeError, match="stop here"):
        await nodes.SplashH3Image.execute(prompt="x", size="1024x1024", seed=1)
    assert calls == [("http://127.0.0.1:8001", IMAGE_MODEL)] * 3


async def test_auto_start_serves_the_image_model(stubbed, fake_bin, tmp_path):
    nodes, _, _ = stubbed
    make, log, _ = fake_bin
    make("good")
    nodes._log_dir = lambda: str(tmp_path)
    port = free_port()
    out = await nodes.SplashH3Image.execute(
        prompt="x", size="1024x1024", seed=1, base_url=f"http://127.0.0.1:{port}")
    assert argvs(log) == [["serve", "--model", "MiniMaxAI/MiniMax-H3-Image", "--offline", "--port", str(port)]]
    assert out.args[0].shape == (1, 1024, 1024, 3)


async def test_launcher_image_model_argv_and_help(fake_bin, tmp_path):
    make, log, _ = fake_bin
    make("bad")
    with pytest.raises(SplashError) as info:
        await launcher.ensure_server(f"http://127.0.0.1:{free_port()}", "pika-6", model=IMAGE_MODEL,
                                     log_dir=str(tmp_path), ready_timeout=30)
    assert info.value.code == "splash_exited"
    assert "`splash install MiniMaxAI/MiniMax-H3-Image`" in str(info.value)
    assert argvs(log)[0][:3] == ["serve", "--model", "MiniMaxAI/MiniMax-H3-Image"]
    assert launcher.serve_argv("splash", 8001, "pika-6", IMAGE_MODEL) == [
        "splash", "serve", "--model", "MiniMaxAI/MiniMax-H3-Image", "--offline", "--port", "8001"]


# ---- conversion --------------------------------------------------------------


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_png_to_image(mode):
    picture = Image.new("RGB", (6, 4), (255, 0, 51)).convert(mode)
    out = io.BytesIO()
    picture.save(out, format="PNG")
    image = convert.png_to_image(out.getvalue())
    assert image.shape == (1, 4, 6, 3) and image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    if mode in ("RGB", "RGBA"):
        assert np.allclose(image[0, 0, 0], [1.0, 0.0, 0.2])


async def test_video_fake_answers_image_route_with_splash_404(fake):
    state, url = fake
    with pytest.raises(SplashError) as info:
        await SplashClient(url).generate_image(options.image_fields("x", "1024x1024", 1))
    assert info.value.code == "not_image_server" and info.value.status == 404
    assert isinstance(state, FakeSplash)


def test_image_example_workflow(stubbed):
    nodes, _, _ = stubbed
    from conftest import ROOT

    workflow = json.loads((ROOT / "example_workflows" / "splash_h3_image.json").read_text())
    assert {node["type"] for node in workflow["nodes"]} == {"SplashH3Image", "SaveImage"}
    image = next(n for n in workflow["nodes"] if n["type"] == "SplashH3Image")
    save = next(n for n in workflow["nodes"] if n["type"] == "SaveImage")
    (link,) = workflow["links"]
    assert link[1] == image["id"] and link[3] == save["id"] and link[5] == "IMAGE"
    names = []
    for item in nodes.SplashH3Image.define_schema().inputs:
        names += [item.id, "control_after_generate"] if item.control_after_generate else [item.id]
    values = dict(zip(names, image["widgets_values"], strict=True))
    assert values["size"] in options.IMAGE_SIZES
    assert (values["control_after_generate"], values["min_generation_area"], values["base_url"]) == (
        "randomize", 0, "http://127.0.0.1:8001")
