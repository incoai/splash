"""What a workflow names and is not here, downloaded by Splash's own installer, where Splash
opened ComfyUI: install/comfyui_models.py, run as a program. ComfyUI's page asks the user first
(web/downloads.js); nothing is fetched without a yes.
"""

import asyncio
import atexit
import contextlib
import json
import logging

import folder_paths
from aiohttp import web

from server import PromptServer

from . import engine

ROUTE = "/splash/download"


class Download:
    """The one at a time, which goes on whatever the page does. `state` is what the page shows of
    the one that runs, or of the last."""

    def __init__(self):
        self.state = self.process = self.task = None
        self.stopped = False  # by the user, maybe before there is a process

    @property
    def running(self):
        return self.task is not None and not self.task.done()

    def tell(self, **news):
        self.state = (self.state or {}) | news
        PromptServer.instance.send_sync("splash.download", self.state)

    def begin(self, names):
        self.state, self.process, self.stopped = None, None, False
        self.tell(state="running", names=names, title="", left=[], done=0, total=0)
        self.task = asyncio.create_task(self._run(names))

    async def _run(self, names):
        try:
            failure = await self._follow(names)
        except Exception as error:  # whatever it is, the page is not to wait for ever
            logging.exception("Splash's download")
            failure = {"message": str(error)}
        finally:
            self.stop_process()
        if not failure:
            self.tell(state="ready")
        elif self.stopped:
            self.tell(state="stopped")
        else:
            logging.error("Splash's download: %s", failure["message"])
            self.tell(state="failed", failure=failure)

    async def _follow(self, names):
        """Has the installer fetch these, tells how far it is, and returns why it failed, if it did."""
        failure, behind, part, before = None, 0, 0, None
        self.process = await _program("fetch", names)
        if self.stopped:
            self.stop_process()
        async for line in self.process.stdout:
            event = _event(line)
            kind = event.get("event")
            if kind == "wanting" and (asked := event["download"]):
                self.tell(
                    title=asked["title"], left=asked["left"], total=asked["bytes"]
                )
            elif kind == "part":
                behind, part, before = behind + part, event["bytes"], None
            elif kind == "download":
                # It counts what of the model was here before too.
                before = event["done"] if before is None else before
                self.tell(done=behind + event["done"] - before)
            elif kind == "folders":
                add(event["folders"])
            elif kind == "error":
                failure = event
        status = await self.process.wait()
        return failure or (
            {"message": f"it ended with status {status}"} if status else None
        )

    def stop(self):
        self.stopped = True
        self.stop_process()

    def stop_process(self):
        if self.process and self.process.returncode is None:
            self.process.terminate()


def _event(line):
    """What the installer reports in a line; what it says to a reader goes into the log."""
    text = line.decode(errors="replace").strip()
    if text.startswith("{"):
        with contextlib.suppress(ValueError):
            return json.loads(text)
    if text:
        logging.info("Splash: %s", text)
    return {}


async def _program(does, names):
    command = await asyncio.to_thread(engine.script, "comfyui_models.py")
    if not command:
        raise engine.NoEngine("Splash's installer is not beside its engine")
    return await asyncio.create_subprocess_exec(
        *command,
        does,
        names,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )


async def _wanting(names):
    """What a download would take, as the page asks its user; or why that cannot be said."""
    program = await _program("wanting", names)
    events = [_event(line) async for line in program.stdout]
    status = await program.wait()
    said = {event.get("event"): event for event in events}
    if status or "folders" not in said:
        message = f"it ended with status {status}"
        return {"failure": said.get("error", {"message": message})}
    add(said["folders"]["folders"])
    return said["wanting"]["download"]


def add(folders):
    """Has ComfyUI look into these too, by kind, after the user's own: it reads the lists of its
    loaders anew by itself."""
    for kind, paths in folders.items():
        for path in paths:
            folder_paths.add_model_folder_path(kind, path)


def offer():
    """Adds the routes by which ComfyUI's page asks what a workflow lacks, and has it downloaded."""
    download, routes = Download(), PromptServer.instance.routes
    atexit.register(download.stop)

    @routes.post(f"{ROUTE}/wanting")
    async def wanting(request):
        try:
            answer = await _wanting(await request.text())
        except Exception as error:
            logging.exception("Splash's download")
            answer = {"failure": {"message": str(error)}}
        return web.json_response(answer)

    @routes.get(ROUTE)
    async def shown(_):
        return web.json_response(download.state)

    @routes.post(ROUTE)
    async def begin(request):
        names = await request.text()
        if download.running:
            return web.Response(status=409)
        download.begin(names)
        return web.json_response(download.state)

    @routes.delete(ROUTE)
    async def stop(_):
        download.stop()
        return web.Response(status=204)
