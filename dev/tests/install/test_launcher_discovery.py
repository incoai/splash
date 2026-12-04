import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from install import launcher


class DiscoveryTests(unittest.TestCase):
    def test_redirect_scopes_credentials_to_the_original_origin(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                received.append(self.headers.get("Authorization"))
                if self.path == "/done":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")
                    return
                self.send_response(302)
                location = (
                    "/next"
                    if self.path == "/start"
                    else f"http://localhost:{self.server.server_port}/done"
                )
                self.send_header("Location", location)
                self.end_headers()

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                with mock.patch.dict(os.environ, SPLASH_API_KEY="fixture"):
                    result = launcher._request_json("/start", port=server.server_port)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(result, {})
        self.assertEqual(received, ["Bearer fixture", "Bearer fixture", None])
