import base64
import http.client
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from server import clef
from server import clef_pointer as pointer
from server import server as api


class PointerTests(unittest.TestCase):
    def test_field_order_and_local_pooling_use_one_prefill(self):
        state = "字" * 240
        fields = {"z": {"type": "text"}, "a": {"type": "text"}}
        model = pointer.PointerHead.__new__(pointer.PointerHead)
        model.null_t = model.span_t = 1.0
        model.weights = {}
        scores = np.zeros((2, len(state), 640), dtype=np.float32)
        units = [(i, i + 1) for i in range(len(state))]
        bounds = np.zeros((2, len(state), 3))
        bounds[0, 20, :2] = 15
        bounds[1, 225, :2] = 15
        with (
            patch.object(
                pointer, "read_features", return_value=(scores, units, 250)
            ) as read,
            patch.object(pointer, "head") as run,
        ):
            run.side_effect = [(bounds, [-2, -2]), (None, [3]), (None, [-4])]
            result, count = model.extract(Mock(), state, fields, 100)
        read.assert_called_once()
        self.assertEqual(list(read.call_args.args[2]), ["a", "z"])
        self.assertEqual(list(result), ["z", "a"])
        self.assertEqual(result["a"]["span"], [20, 21])
        self.assertIsNone(result["z"]["value"])
        self.assertEqual(count, 250)
        self.assertEqual(
            [c.args[0].shape[1] for c in run.call_args_list], [240, 105, 105]
        )

    def test_joint_decode_never_returns_reversed_span(self):
        scores = np.array([[0, 5], [6, 2], [4, 3]])
        self.assertEqual(pointer.best_span(scores), (1, 2))

    def test_offsets_are_codepoints_and_preserve_whitespace(self):
        worker = Mock()
        worker.tokenize_segment.side_effect = lambda s: list(s.encode())
        state = "💧發言：Zoë  Li，結束。"
        wire, units, _ = pointer.encode(worker, state, {"who": {"type": "text"}})
        self.assertEqual(
            wire["pointer"][0][1] - wire["pointer"][0][0], len(state.encode())
        )
        logits = np.zeros((len(units), 2))
        logits[units.index((4, 7)), 0] = 12
        logits[units.index((9, 11)), 1] = 12
        result = pointer.decode(state, {"type": "text"}, units, logits, 8)
        self.assertEqual(result["span"], [4, 11])
        self.assertEqual(result["value"], "Zoë  Li")

    def test_null_preserves_guess_without_exposing_a_span(self):
        field = {"type": "text", "null_threshold": 0.05}
        result = pointer.decode("Lin", field, [(0, 3)], np.zeros((1, 2)), 2)
        self.assertIsNone(result["value"])
        self.assertEqual(result["guess"], "Lin")
        self.assertNotIn("span", result)

    def test_typed_answers_must_include_the_pointed_position(self):
        for kind, text, expected in [
            ("date", "2 May 2026", "2026-05-02"),
            ("date", "2026-02-30", None),
            ("time", "9:30", "09:30"),
            ("number", "$1,234.50", 1234.5),
            ("number", "Unknown; another field is 20", None),
        ]:
            with self.subTest(kind=kind, source=text):
                units = [m.span() for m in pointer._UNIT.finditer(text)]
                result = pointer.decode(
                    text, {"type": kind}, units, np.zeros((len(units), 2)), 5
                )
                self.assertEqual(result["value"], expected)

    def test_capacity_before_inference(self):
        worker = Mock()
        worker.tokenizer.tokenize_segment.side_effect = lambda s: list(s.encode())
        with self.assertRaisesRegex(ValueError, "times fields"):
            pointer.read_features(
                worker, "a " * 1000, {str(i): {} for i in range(32)}, 0
            )
        worker._exchange.assert_not_called()

    def test_worker_reply_must_match_the_sent_ids(self):
        worker = Mock()
        worker.tokenizer.tokenize_segment.side_effect = lambda s: list(s.encode())
        worker._exchange.return_value = {
            "tokens": 1,
            "affinities": base64.b64encode(np.zeros(160, dtype="<f4")),
        }
        with self.assertRaisesRegex(RuntimeError, "invalid Clef pointer features"):
            pointer.read_states(worker, "Lin", {"a": {"type": "text"}}, 0)

    def test_head_rejects_a_missing_parameter(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.npz"
            np.savez(path, version=np.array(1))
            with self.assertRaisesRegex(ValueError, "invalid pointer head parameter"):
                pointer.PointerHead(path)

    def test_extraction_head_requires_the_metal_worker(self):
        args = SimpleNamespace(device="cpu", worker_python=Path("python"))
        with patch.dict(os.environ, {"SPLASH_CLEF_POINTER_HEAD": "head.npz"}):
            with self.assertRaisesRegex(OSError, "requires the native Metal"):
                with clef.open_worker(args):
                    pass


class PointerHTTPTests(unittest.TestCase):
    def setUp(self):
        self.worker = Mock()
        self.worker.pointer.name = "pointer-v1"
        self.worker.pointer.extract.return_value = ({"name": {"value": "Lin"}}, 32)
        self.server = api.FrontendServer(
            ("127.0.0.1", 0), clef.ClefApp(self.worker), api_key="check", webui=False
        )
        thread = threading.Thread(target=self.server.serve_forever)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.body = {"state": "Lin", "fields": {"name": {"type": "text"}}}

    def post(self, body, key="check"):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=4)
        try:
            headers = {
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            }
            connection.request("POST", "/v1/clairic", json.dumps(body), headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_route_is_opt_in_authenticated_and_uses_one_worker(self):
        self.assertNotIn(("POST", "/v1/clairic"), api.CLEF_ROUTES)
        self.assertEqual(self.post(self.body, "wrong")[0], 401)
        code, body = self.post({**self.body, "options": {"return_state_text": True}})
        self.assertEqual(code, 200)
        self.assertEqual(body["state_text"], "Lin")
        self.assertEqual(body["usage"]["passes"], 1)
        self.worker.pointer.extract.assert_called_once()
        self.assertIs(self.worker.pointer.extract.call_args.args[0], self.worker)

    def test_reject_unhandled_requests_instead_of_partial_answers(self):
        for overrides in [
            {"images": ["data:image/png;base64,AA=="]},
            {"fields": {"a": {"type": "forecast"}}},
            {"fields": {"a": {"type": "number", "unit": "minutes"}}},
            {"fields": {"who": {"type": "text", "null_threshold": True}}},
            {"fields": {"who": {"type": "text", "instructions": 2}}},
            {"state": "  "},
        ]:
            with self.subTest(overrides=overrides):
                self.assertEqual(self.post({**self.body, **overrides})[0], 400)
        self.worker.pointer.extract.assert_not_called()

    def test_worker_failure_is_a_server_error(self):
        self.worker.pointer.extract.side_effect = RuntimeError("reply truncated")
        self.assertEqual(self.post(self.body)[0], 500)
