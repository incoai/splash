# A launcher for an installed audio model that serves enough of the transcription API for
# local-model dictation tests: a ready serve record, /v1/models, and a
# /v1/audio/transcriptions answer that stores the multipart request bytes.
import json
import os
import runpy
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

root = Path(__file__).resolve().parents[1]
port = int(sys.argv[sys.argv.index("--port") + 1])
model = sys.argv[sys.argv.index("--model") + 1]
runpy.run_path(str(Path(__file__).with_name("app_bound.py")))["end_with_app"]()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply(
                200,
                {
                    "data": [
                        {
                            "id": model,
                            "input_modalities": ["audio"],
                            "limits": {
                                "request_bytes": 134217728,
                                "audio_seconds": 35,
                            },
                        }
                    ]
                },
            )
        elif self.path == "/status":
            self.reply(200, {"active_requests": [], "metrics": {}})
        else:
            self.reply(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path != "/v1/audio/transcriptions":
            self.reply(404, {"error": {"message": "not found"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        (root / "dictation-request.bin").write_bytes(body)
        self.reply(200, {"text": f"hello from {model}"})


server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
record = root / "build/runtime" / f"serve-{port}.json"
record.parent.mkdir(parents=True, exist_ok=True)
record.write_text(json.dumps({"pid": os.getpid(), "phase": "ready"}))


def stop(*_):
    record.unlink(missing_ok=True)
    os._exit(0)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
while True:
    time.sleep(1)
