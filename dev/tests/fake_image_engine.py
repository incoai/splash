"""An image model's engine (ImageRuntime) for the
server's tests: fake_image_engine.py LOG STEP_SECONDS [fail | hold]. It
announces ImageReady with the bounds of stage 1 (no references). Each
request encodes and prepares at once, denoises in six steps of
STEP_SECONDS, unless a Cancel ends it, and decodes its canvas: every pixel
the request's seed's three low bytes; with `fail`, the engine's error
instead. With `hold`, the first request waits at its first step for its
Cancel, a minute at most. LOG gets a JSON line per request, with its canvas,
steps, seed, tokens and DiT, and per cancel."""

import json
import os
import select
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dev.tests import image_peer  # noqa: E402
from server import image_protocol as wire  # noqa: E402
from server import protocol, video_protocol  # noqa: E402

STEPS = 6
# The bounds a stage 1 engine announces: one request at a time, the text
# encoder's rows (TextEncoder::kMaximumPresentationTokens), a canvas side,
# no references, a canvas's pixels.
READY = wire.ImageReadyEvent(1, 32768, 8192, 0, 20_000_000)


def pixel(seed):
    return seed.to_bytes(8, "little")[:3]


def main(log, step_seconds, mode):
    reader, pending, cancelled = image_peer.ClientFrameReader(), [], set()

    def send(event):
        sys.stdout.buffer.write(image_peer.serialize_event(event))
        sys.stdout.buffer.flush()

    def note(**record):
        log.write(json.dumps(record) + "\n")
        log.flush()

    def poll(timeout):
        if select.select([sys.stdin], [], [], timeout)[0]:
            data = os.read(sys.stdin.fileno(), 1 << 16)
            if not data:
                raise SystemExit(0)
            for message, _ in reader.feed(data):
                if isinstance(message, protocol.CancelFrame):
                    cancelled.add(message.request_id)
                    note(cancel=message.request_id)
                else:
                    pending.append(message)

    def progress(number, phase, step, steps):
        send(video_protocol.VideoProgressEvent(number, phase, step, steps, 1000, 0))

    send(READY)
    while True:
        while not pending:
            poll(None)
        request = pending.pop(0)
        number = request.request_id
        note(request=number, tokens=list(request.prompt_tokens), dit=request.dit,
             size=f"{request.width}x{request.height}", steps=request.steps,
             seed=request.seed)  # fmt: skip
        for phase in (
            video_protocol.VideoPhase.ENCODE,
            video_protocol.VideoPhase.PREPARE,
        ):
            progress(number, phase, 0, 1)
            progress(number, phase, 1, 1)
        for step in range(STEPS + 1):
            if number in cancelled:
                send(protocol.ErrorEvent(protocol.FailureClass.REQUEST_ERROR, number, False,
                                         b"cancelled", b"the request was cancelled"))  # fmt: skip
                break
            progress(number, video_protocol.VideoPhase.DENOISE, step, STEPS)
            if mode == "hold" and number == 1 and step == 0:
                held = time.monotonic() + 60
                while number not in cancelled and time.monotonic() < held:
                    poll(max(0.0, held - time.monotonic()))
            poll(step_seconds)
        else:
            if mode == "fail":
                send(protocol.ErrorEvent(protocol.FailureClass.REQUEST_ERROR, number, False,
                                         b"image_engine_failed", b"the image VAE failed"))  # fmt: skip
                continue
            progress(number, video_protocol.VideoPhase.DECODE, 0, 1)
            progress(number, video_protocol.VideoPhase.DECODE, 1, 1)
            pixels = pixel(request.seed) * (request.width * request.height)
            send(wire.ImageOutputEvent(number, request.width, request.height, 7,
                                       wire.ImageOutputFormat.RGB8, pixels))  # fmt: skip


if __name__ == "__main__":
    with open(sys.argv[1], "a") as log:
        main(log, float(sys.argv[2]), (sys.argv[3:] or [None])[0])
