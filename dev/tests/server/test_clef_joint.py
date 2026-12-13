import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from server.clef_joint import WIDTH, JointHead, answers, intervals, joint, load_pointer
from server.clef_pointer import _UNIT, read_states


class JointTests(unittest.TestCase):
    def test_currency_prefix_and_preceding_text_do_not_corrupt_dates(self):
        text = "NT$1,800 for 12 on 2026-06-05"
        units = [m.span() for m in _UNIT.finditer(text)]
        fields = {"cost": {"type": "number"}, "when": {"type": "date"}}
        z = np.full((2, len(units) * WIDTH + 1), -np.inf)
        for i, (spec, value) in enumerate(
            zip(fields.values(), ("NT$1,800", "2026-06-05"))
        ):
            mask = intervals(text, spec, units)
            idx = next(
                (a, b)
                for a, b in zip(*np.where(mask))
                if text[units[a][0] : units[a + b][1]] == value
            )
            z[i, idx[0] * WIDTH + idx[1]] = 5
            z[i, -1] = 0
        result = answers(text, fields, units, z, 1)
        self.assertEqual(result["cost"]["value"], 1800)
        self.assertEqual(result["cost"]["source_span"], [0, 8])
        self.assertEqual(result["when"]["value"], "2026-06-05")

    def test_absence_competes_with_whole_spans(self):
        state = "葉春在場，葉春轉交。"
        units = [m.span() for m in _UNIT.finditer(state)]
        z = np.full((2, len(units) * WIDTH + 1), -np.inf)
        z[:, 5 * WIDTH + 1] = 1
        z[:, -1] = 0
        fields = {
            "who": {"type": "text"},
            "strict": {"type": "text", "null_threshold": 0.05},
        }
        actual = answers(state, fields, units, z, 1)
        self.assertEqual(actual["who"]["span"], [5, 7])
        self.assertEqual(actual["strict"]["guess"], "葉春")
        self.assertIsNone(actual["strict"]["value"])
        self.assertNotIn("span", actual["strict"])

    def test_impossible_typed_values_have_no_guesses(self):
        text = "No time was announced."
        fields = {"when": {"type": "time"}}
        units = [m.span() for m in _UNIT.finditer(text)]
        weights: dict[str, np.ndarray] = {"length": np.zeros((4, WIDTH))}
        for layer, shape in (
            ("encode", (1, 1)),
            ("local", (1, 5)),
            ("combine", (1, 5)),
            ("pair", (35, 1)),
            ("absent", (1, 1)),
        ):
            weights[layer + ".weight"] = np.zeros(shape)
            weights[layer + ".bias"] = np.zeros(shape[0])
        pred = joint(np.ones((1, len(units), 1)), text, fields, units, weights)
        result = answers(text, fields, units, pred, 1)["when"]
        self.assertEqual(result["p_null"], 1)
        self.assertIsNone(result["guess"])

    def test_tap_selects_last_subtoken_once(self):
        worker = Mock()
        worker.tokenizer.tokenize_segment.side_effect = lambda s: list(
            s.encode("utf-8")
        )

        def reply(wire, deadline):
            self.assertEqual(wire["pointer_layer"], 1)
            n = len(wire["ids"])
            first, stop = wire["pointer"][0]
            self.assertEqual(stop - first, 5)
            states = np.zeros((n, 2048), dtype="<u2")
            states[first + 2] = 0x3F80
            states[stop - 1] = 0x4000
            return {
                "tokens": n,
                "pointer_hidden": base64.b64encode(states),
                "affinities": base64.b64encode(np.zeros((160, 4, 5), dtype="f")),
            }

        worker._exchange.side_effect = reply
        _, units, _, hidden = read_states(worker, "文 A", {"a": {}}, 0, layer=1)
        worker._exchange.assert_called_once()
        self.assertEqual(units, [(0, 1), (2, 3)])
        np.testing.assert_equal(hidden[:, 0], [1, 2])

    def test_transfer_requires_matching_layers(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            JointHead({"layer": np.array(1)}, {"pointer_layers": [1, 2, 3]})

    def test_load_pointer_rejects_invalid_archives(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            garbage = root / "garbage.npz"
            garbage.write_bytes(b"not an archive")
            missing = root / "missing.npz"
            np.savez(missing, temperature=np.float32(1))
            unsupported = root / "unsupported.npz"
            np.savez(unsupported, version=np.array(3))
            for path in (garbage, missing, unsupported):
                with self.subTest(path=path.name), self.assertRaises(ValueError):
                    load_pointer(path, {})

    def test_a_missing_joint_parameter_is_a_value_error(self):
        with self.assertRaisesRegex(ValueError, "invalid joint pointer parameter"):
            JointHead({}, {"pointer_layers": [16, 28, 40]})
