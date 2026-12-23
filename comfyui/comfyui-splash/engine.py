"""Splash's engine as a program beside ComfyUI: finding it, and talking with it.

Each side writes messages, one after another: a line of JSON, and after it as many
bytes as its `bytes` says, if it has one. The engine answers every message but
`cancel` with one last event, and may report its progress before. The rows that go
back and forth between blocks are in memory that both map. docs/steps.md
lists the messages.
"""

import collections
import ctypes
import json
import logging
import mmap
import os
import select
import subprocess
import threading
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import torch

PROTOCOL = 1
SETTING = "SPLASH_ENGINE"
APPS = ("~/Applications/Splash.app", "/Applications/Splash.app")
RUNTIME = "Contents/Resources/splash"  # in an app
# How often a wait looks whether it was given up, in seconds.
LOOK = 0.1

# The name and the command of the Splash that computes, once one has started.
chosen = None, None


class EngineError(RuntimeError):
    """What the engine refused or failed at, in its own words."""

    lasts = False  # whether it would be so again for the same model


class NoEngine(EngineError):
    """There is none here, or none for a file."""

    lasts = True


class EngineEnded(EngineError):
    """The engine is gone, and with it all that it held."""


def candidates():
    """What may be Splash, the setting's first: a name to tell, and a command."""
    if setting := os.environ.get(SETTING):
        yield f"{SETTING}={setting}", [setting]
        return
    for app in map(os.path.expanduser, APPS):
        if (engine := Path(app, RUNTIME, "engine/splash")).is_file():
            yield app, [str(engine)]
    for folder in os.get_exec_path():
        if os.access(splash := os.path.join(folder, "splash"), os.X_OK):
            yield splash, [splash]


def start(look=lambda: None):
    """The first Splash whose engine takes this plugin's messages. `look`: as in Engine.ask."""
    global chosen
    refused = []
    for name, command in candidates():
        try:
            engine = Engine([*command, "steps"], look)
        except (OSError, EngineError) as error:
            refused.append(f"{name}: {error}")
            continue
        if name != chosen[0]:
            logging.info("Found Splash %s (%s)", engine.version, name)
            chosen = name, command
        return engine
    raise NoEngine(
        "there is no Splash here that can. Install the Splash app or update it, and start ComfyUI again. "
        + (f"Tried: {'; '.join(refused)}" if refused else "None was found")
    )


def program():
    """The program of the Splash whose engine computes."""
    if not chosen[0]:
        start().close()
    return chosen[1][0]


def script(name):
    """The command of one of the scripts in install/ of that Splash; None where it is a program
    alone."""
    root = Path(program()).resolve().parents[1]
    file = root / "install" / name
    for python in (root / "python/bin/python3", root / ".venv/bin/python"):
        if file.is_file() and python.is_file():
            return [str(python), "-I", "-B", "-u", str(file)]
    return None


libc = ctypes.CDLL(None)


def _fetch(tensor):
    """Has macOS read all of a tensor that ComfyUI has mapped from a file. Touched page by page, as it
    is sent, a LoRA of 2 GB took three times as long."""
    if tensor.device.type == "cpu":
        end = tensor.data_ptr() + tensor.nbytes
        first = tensor.data_ptr() // mmap.PAGESIZE * mmap.PAGESIZE
        libc.madvise(
            ctypes.c_void_p(first), ctypes.c_size_t(end - first), mmap.MADV_WILLNEED
        )


def _bytes(tensor):
    return memoryview(
        tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
    )


class Engine:
    """A running engine. One request at a time, from any thread. `give`: gives the tensors of a
    source's number and their names, for which the engine may ask while it answers."""

    def __init__(self, command, look=lambda: None):
        # In a session of its own: Ctrl-C is ComfyUI's to handle, whose end closes the engine's input.
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        self.lock = threading.Lock()
        self.version = None  # until it is ready
        self.unread = bytearray()
        self.said = collections.deque(maxlen=20)
        self.shared = self.give = None
        self.listener = threading.Thread(target=self._listen, daemon=True)
        self.listener.start()
        try:
            self.version = self._first_word(look)
        except BaseException:
            self.close()
            raise

    def _first_word(self, look):
        """The engine's version, if it takes this plugin's messages."""
        try:
            ready = self._event(look)
        except ValueError:
            ready = None
        except EngineEnded:
            said = f" ({self.said[-1]})" if self.said else ""
            raise EngineError(
                f"it is too old, and has no command `steps`{said}"
            ) from None
        if not isinstance(ready, dict) or ready.get("event") != "ready":
            raise EngineError("it does not know the command `steps`")
        if ready["protocol"] != PROTOCOL:
            older = "the plugin" if ready["protocol"] > PROTOCOL else "Splash"
            raise EngineError(
                f"Splash {ready['version']} speaks version {ready['protocol']} of the protocol and the plugin "
                f"version {PROTOCOL}: update {older}"
            )
        return ready["version"]

    def ask(self, message, tensors=(), look=lambda: None, progress=lambda *_: None):
        """The last event that answers a message, and the float32 values after it, if any.
        Tensors follow the message as float32. `look` is called again and again until then,
        and `progress` with the blocks done and all. What either raises stops the engine,
        which ends the block that it runs, and is raised once it is ready for the next."""
        parts = [_bytes(tensor.to(torch.float32)) for tensor in tensors]
        stop = None

        def tell(listener, *news):
            nonlocal stop
            if stop:
                return
            try:
                listener(*news)
            except BaseException as error:
                stop = error
                self._write({"do": "cancel"})

        def answer():
            self._write(message, parts)
            while True:
                event = self._event(lambda: tell(look))
                if event["event"] == "progress":
                    tell(progress, event["done"], event["total"])
                elif event["event"] == "want":
                    tell(self._give, event["id"], event["names"])
                else:
                    return event, self._values(event.get("bytes"))
                tell(look)

        with self.lock:
            try:
                event, values = answer()
            except EngineEnded:
                # Whoever stopped it does not want it done by another one.
                if not stop:
                    raise
        if stop:
            raise stop
        if event["event"] == "error":
            raise EngineError(event["message"])
        return event, values

    def _give(self, number, names):
        """Sends tensors that the engine wants while it works, in their own types."""
        tensors = list(self.give(number, names))
        for tensor in tensors:
            _fetch(tensor)
        self._write({"do": "take"}, map(_bytes, tensors))

    def exchange(self, message, rows, tensors=(), **hears):
        """Has the engine turn rows into others of the same shape and type, through shared memory."""
        # Of the types that a node may have ComfyUI compute in, the engine takes two.
        kind = torch.bfloat16 if rows.dtype == torch.bfloat16 else torch.float32
        self._share(rows.numel() * kind.itemsize)
        place = torch.frombuffer(self.shared.buf, dtype=kind, count=rows.numel())
        place = place.view(rows.shape)
        place.copy_(rows)
        name = "BF16" if kind == torch.bfloat16 else "F32"
        self.ask(message | {"type": name}, tensors, **hears)
        return place.to(rows.device, rows.dtype, copy=True)

    def _share(self, size):
        if self.shared and self.shared.size >= size:
            return
        self._unshare()
        shared = SharedMemory(create=True, size=size)
        try:
            self.ask({"do": "share", "name": shared.name, "size": size})
        finally:
            shared.unlink()  # both have it mapped, and it goes with them
        self.shared = shared

    def _unshare(self):
        shared, self.shared = self.shared, None
        if shared:
            try:
                shared.close()
            except BufferError:
                pass  # a tensor over it still lives, and closes it as it goes

    def close(self):
        """Ends the engine, which leaves when its input ends."""
        self._unshare()
        self.process.stdin.close()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def _listen(self):
        with self.process.stderr as stderr:
            for line in map(bytes.rstrip, iter(stderr.readline, b"")):
                self.said.append(line.decode(errors="replace"))
                if self.version:
                    logging.info("Splash: %s", self.said[-1])

    def _ended(self):
        status = self.process.wait()
        self.listener.join(1)
        return EngineEnded(
            "\n".join([f"Splash's engine ended with status {status}.", *self.said])
        )

    def _write(self, message, parts=()):
        parts = list(parts)
        size = {"bytes": sum(map(len, parts))} if parts else {}
        try:
            for part in (
                memoryview(json.dumps(message | size).encode() + b"\n"),
                *parts,
            ):
                while part:
                    part = part[self.process.stdin.write(part) :]
        except (BrokenPipeError, ValueError):
            raise self._ended() from None

    def _event(self, look):
        output = self.process.stdout
        while b"\n" not in self.unread:
            while not select.select([output], [], [], LOOK)[0]:
                look()
            if not (part := os.read(output.fileno(), 1 << 16)):
                raise self._ended()
            self.unread += part
        line, _, self.unread = self.unread.partition(b"\n")
        return json.loads(line)

    def _values(self, count):
        if count is None:
            return None
        values = bytearray(count)
        have = min(count, len(self.unread))
        values[:have] = self.unread[:have]
        del self.unread[:have]
        rest = memoryview(values)[have:]
        while rest:
            if not (got := self.process.stdout.readinto(rest)):
                raise self._ended()
            rest = rest[got:]
        return torch.frombuffer(values, dtype=torch.float32)
