# A launcher that starts like `splash serve`, each step awaiting a file the test writes
# to the runtime's folder.
import json
import os
import runpy
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

root = Path(__file__).resolve().parents[1]
port = int(sys.argv[sys.argv.index("--port") + 1])


def after(name):
    while not (root / name).exists():
        time.sleep(0.02)


def record(phase, **fields):
    path = root / "build/runtime" / f"serve-{port}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": os.getpid(), "phase": phase} | fields))


# From the start, so that one held loading or warming ends with the app too.
runpy.run_path(str(Path(__file__).with_name("app_bound.py")))["end_with_app"]()


record("loading")
after("loaded")
if (root / "refused").exists():
    sys.exit(1)
record("warming", warmup={"steps_done": 3, "steps": 10})
after("warm")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = {}
        if self.path == "/v1/models":
            body = {
                "data": [
                    {
                        "input_modalities": ["text", "image"],
                        "reasoning": {
                            "thinks": True,
                            "efforts": ["low", "medium", "high"],
                            "default": "medium",
                        },
                    }
                ]
            }
        if self.path == "/status":
            # Milliseconds since the status snapshot, from the file "stale"; ten minutes
            # if empty.
            running = []
            age = None
            if (root / "stale").exists():
                age = float((root / "stale").read_text() or 600_000)
            if (root / "answering").exists():
                running = [
                    {
                        "id": 1,
                        "phase": "decode",
                        "prompt_tokens": 13,
                        "prompt_processed": 13,
                        "generated_tokens": 1,
                        "age_ms": 400,
                    }
                ]
                if age is None and (root / "finished").exists():
                    age = 600_000.0
            if (root / "running.json").exists():
                running = json.loads((root / "running.json").read_text())
            body = {
                "active_requests": running,
                "metrics": {"decode_tokens_per_second": 41.6},
                "transport": {
                    "status_stale": age is not None,
                    "status_age_ms": age or 0.0,
                    "recovering": (root / "recovering").exists(),
                },
            }
            if (root / "cache-off").exists():
                body["disk"] = {"capacity_bytes": 0, "off_reason": (root / "cache-off").read_text()}
            if (root / "plain-deleted").exists():
                body.setdefault("disk", {})["plain_deleted_bytes"] = 12_400_000_000
        overloaded = root / "overload-status"
        refused = self.path == "/status" and overloaded.exists()
        if refused:
            overloaded.unlink()
            body = {"error": {"code": "frontend_overloaded"}}
        data = json.dumps(body).encode()
        self.send_response(503 if refused else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        busy = root / "busy-gpu-share"
        taken = not busy.exists() and not (root / "recovering").exists()
        if taken:
            (root / "gpu-share").write_text(str(body["percent"]))
        busy.unlink(missing_ok=True)
        data = b"{}"
        later = (root / "later-gpu-share").exists()
        self.send_response(503 if not taken else 202 if later else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def stop():
    after("broken")
    record("failed", failure={"kind": "stopped", "message": "x"})
    os._exit(69)


def answer():
    after("answering")
    print(
        time.strftime("%F %T") + " Started · request 1 · input 13 · cached 0",
        flush=True,
    )
    after("finished")
    print(
        time.strftime("%F %T")
        + " Done · request 1 · input 13 · cached 0 · output 1 · TTFT 0.4s · 2.5 tok/s",
        flush=True,
    )


server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
threading.Thread(target=answer, daemon=True).start()
record("ready")
threading.Thread(target=stop, daemon=True).start()
server.serve_forever()
