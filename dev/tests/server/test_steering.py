import math
import unittest

from dev.tests import native_peer
from server import protocol as wire
from server import request_fields
from server import serve_options
from server.errors import APIError


class SteeringTests(unittest.TestCase):
    def test_request_fields_steering_validation_and_preset(self):
        preset = ("refusal", 1.0, 0.0)
        self.assertEqual(request_fields.steering({}, preset), preset)
        self.assertEqual(
            request_fields.steering(
                {"steering": {"vector": "verbosity", "add_scale": -0.075}}, preset
            ),
            ("verbosity", 0.0, -0.075),
        )
        with self.assertRaises(APIError):
            request_fields.steering({"steering": "bad"}, preset)
        with self.assertRaises(APIError):
            request_fields.steering({"steering": {"proj_scale": 1.0}}, preset)
        with self.assertRaises(APIError):
            request_fields.steering(
                {"steering": {"vector": "refusal", "proj_scale": math.nan}}, preset
            )

    def test_serve_options_steering_alias_and_engine_argv(self):
        from server import server

        parsed = serve_options.parse_steering_alias("qwen4-direct=refusal:1.0:-0.25")
        self.assertEqual(parsed, ("qwen4-direct", ("refusal", 1.0, -0.25)))
        self.assertEqual(
            serve_options.parse_steering_alias("qwen4-zh=zh::0.066727"),
            ("qwen4-zh", ("zh", 0.0, 0.066727)),
        )

        args = server.parse_args(
            [
                "--model",
                "owner/repo",
                "--steering-vec",
                "/tmp/a.svec",
                "--steering-vec",
                "/tmp/b.svec",
                "--steering-alias",
                "qwen4-direct=refusal:1.0:-0.25",
                "/tmp/model",
            ]
        )
        argv = serve_options.engine_argv(args)
        self.assertIn("--steering-vec", argv)
        idx = argv.index("--steering-vec")
        self.assertEqual(
            argv[idx : idx + 4],
            ["--steering-vec", "/tmp/a.svec", "--steering-vec", "/tmp/b.svec"],
        )

    def test_protocol_request_steering_roundtrip(self):
        frame = native_peer.request_frame(
            steering_vector_name="refusal",
            steering_proj_scale=1.0,
            steering_add_scale=-0.125,
        )
        wire_bytes = wire.serialize_message(frame)
        ((decoded, _raw),) = native_peer.ClientFrameReader().feed(wire_bytes)
        self.assertEqual(decoded.steering_vector_name, "refusal")
        self.assertAlmostEqual(decoded.steering_proj_scale, 1.0, places=6)
        self.assertAlmostEqual(decoded.steering_add_scale, -0.125, places=6)
